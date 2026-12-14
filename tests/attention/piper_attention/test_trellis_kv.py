"""Public-contract tests for TrellisKVPagePool freeze and dense/sparse decode operators."""

from __future__ import annotations

import math

import pytest
import torch
import triton
from _accelerators import rdna4_available, sm8x_available, sm12x_available
from torch._dynamo.testing import CompileCounterWithBackend
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.autograd import forward_ad
from torch.fx.experimental.symbolic_shapes import ShapeEnv

from piper_kernels.attention import (
    SparseIndexerKeyCache,
    TrellisKVPagePool,
    freeze_trellis_kv_pages_,
    merge_attention_lse,
    sparse_indexer_topk,
    trellis_attention_decode,
    trellis_kv_storage_specs,
    update_sparse_indexer_keys_,
)
from piper_kernels.attention._trellis_kv.reference import trellis_kv_attention_reference
from piper_kernels.ops import PreparedActivation, linear, prepare_input
from piper_kernels.weights import ConvRotInt8Tensor, ConvRotTrellisTensor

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
    reason="TrellisKVPagePool compute kernels require a supported CUDA or ROCm GPU",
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
    elem = torch.arange(head_dim, device=bitstreams.device, dtype=torch.int64)
    bit_off = elem * bpw
    wi = bit_off >> 5
    rel = bit_off & 31
    w0 = bs_row[:, wi]
    w1 = bs_row[:, (wi + 1) % wpb]
    win = torch.where(
        rel[None, :] == 0,
        w0,
        (w0 >> rel[None, :]) | (w1 << (32 - rel[None, :])),
    )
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
        pool.key_scale,
        bpw=int(pool.key_bpw),
        head_dim=head_dim,
    )
    v = _decode_trellis_side(
        pool.value_bitstreams,
        pool.value_scale,
        bpw=int(pool.value_bpw),
        head_dim=head_dim,
    )
    return k, v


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
        (num_pages, page_tokens, kv_heads, head_dim),
        generator=gen,
        device=device,
        dtype=torch.float32,
    )
    v = torch.randn(
        (num_pages, page_tokens, kv_heads, head_dim),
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
    kv_heads = raw_k.shape[2]
    head_dim = raw_k.shape[-1]
    gqa = q_heads // kv_heads
    gen = torch.Generator(device=dev).manual_seed(seed)
    q = torch.randn(
        (batch, seq_q, q_heads, head_dim),
        generator=gen,
        device=dev,
        dtype=torch.float32,
    )
    k_flat = raw_k.permute(2, 0, 1, 3).reshape(kv_heads, -1, head_dim).to(torch.float32)
    n_tok = k_flat.shape[1]
    for h_kv in range(kv_heads):
        picks = torch.randint(0, n_tok, (batch, seq_q, gqa), generator=gen, device=dev)
        q[:, :, h_kv * gqa : (h_kv + 1) * gqa] += 0.9 * k_flat[h_kv, picks]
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
@pytest.mark.parametrize("page_tokens", [4, 16, 32, 64])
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
    assert tuple(specs.keys()) == (
        "key_bitstreams",
        "key_scale",
        "value_bitstreams",
        "value_scale",
    )
    assert specs["key_bitstreams"] == (
        (3, 2, page_tokens, (key_bpw * head_dim) // 32),
        torch.uint32,
    )
    assert specs["key_scale"] == ((3, 2, page_tokens), torch.float32)
    assert specs["value_bitstreams"] == (
        (3, 2, page_tokens, (value_bpw * head_dim) // 32),
        torch.uint32,
    )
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
    assert len(pool.buffers()) == 4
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

    # page_tokens=4 with kv_heads=1 remains naturally 16-byte aligned across all 4 buffers.
    pool4, _ = _make_strided_pool(3, 1, 128, page_tokens=4, key_bpw=4, value_bpw=3, device="cpu")
    assert pool4.page_tokens == 4
    assert pool4.kv_heads == 1

    with pytest.raises(ValueError, match="head_dim must be one of 128, 256"):
        trellis_kv_storage_specs(2, 2, 64)
    with pytest.raises(ValueError, match="page_tokens must be one of 4, 16, 32, 64"):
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
    overlap_bufs[2] = base.key_bitstreams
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
    k_d256 = torch.empty(1, 64, 2, 256, device="meta", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="head_dim"):
        freeze_trellis_kv_pages_(
            k_d256, k_d256, pool_d128, torch.empty(1, device="meta", dtype=torch.int32)
        )
    q_d256 = torch.empty(1, 1, 4, 256, device="meta", dtype=torch.bfloat16)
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

    k = torch.randn(1, 64, 2, 128, dtype=torch.bfloat16)
    v = torch.randn(1, 64, 2, 128, dtype=torch.bfloat16)
    pids = torch.tensor([0], dtype=torch.int32)
    with pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"):
        freeze_trellis_kv_pages_(k, v, pool, pids)
    assert [buf._version for buf in pool.buffers()] == versions_before
    for buf, snap in zip(pool.buffers(), snapshots, strict=True):
        assert torch.equal(buf, snap)

    q = torch.randn(1, 2, 4, 128, dtype=torch.bfloat16)
    npages = torch.tensor([1], dtype=torch.int32)
    with pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"):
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
        k_meta = torch.empty(1, 64, 2, 128, device="meta", dtype=torch.bfloat16)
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
        .view(1, 64, 2, 128)
    )
    with pytest.raises(ValueError, match="must not overlap"):
        freeze_trellis_kv_pages_(k_alias, v, pool_big, pids)


def test_trellis_sparse_and_sinks_validation() -> None:
    mpool = TrellisKVPagePool.empty(4, 2, 128, device="meta")
    mq = torch.empty(2, 1, 6, 128, device="meta", dtype=torch.bfloat16)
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
    k_meta = torch.empty(2, 32, 2, 256, device="meta", dtype=torch.bfloat16)
    v_meta = torch.empty_like(k_meta)
    p_meta = torch.empty(2, device="meta", dtype=torch.int32)
    freeze_trellis_kv_pages_(k_meta, v_meta, pool_meta, p_meta)

    q_meta = torch.empty(2, 7, 8, 256, device="meta", dtype=torch.bfloat16)
    pt_meta = torch.empty(2, 4, device="meta", dtype=torch.int32)
    np_meta = torch.empty(2, device="meta", dtype=torch.int32)
    tk_meta = torch.empty(2, 32, 2, 256, device="meta", dtype=torch.bfloat16)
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
    assert lse_meta.shape == (2, 7, 8)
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
    assert lse_sp.shape == (2, 7, 8)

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
        k_fake = torch.empty(2, 64, 2, 128, device="cuda", dtype=torch.float16)
        v_fake = torch.empty_like(k_fake)
        p_fake = torch.empty(2, device="cuda", dtype=torch.int32)
        freeze_trellis_kv_pages_(k_fake, v_fake, pool_fake, p_fake)

        q_fake = torch.empty((sym_b, sym_sq, 8, 128), device="cuda", dtype=torch.float16)
        np_fake = torch.empty((sym_b,), device="cuda", dtype=torch.int32)
        out_fake, lse_fake = trellis_attention_decode(
            q_fake, pool_fake, None, np_fake, return_lse=True
        )
        assert out_fake.shape == (sym_b, sym_sq, 8, 128)
        assert lse_fake.shape == (sym_b, sym_sq, 8)

        bi_fake = torch.empty((sym_b, 16), device="cuda", dtype=torch.int32)
        nb_fake = torch.empty((sym_b,), device="cuda", dtype=torch.int32)
        out_sf, lse_sf = trellis_attention_decode(
            q_fake, pool_fake, block_indices=bi_fake, num_blocks=nb_fake, return_lse=True
        )
        assert out_sf.shape == (sym_b, sym_sq, 8, 128)
        assert lse_sf.shape == (sym_b, sym_sq, 8)

        # page_tokens=4 symbolic tracing (physical sparse without page_table)
        pool4_fake = TrellisKVPagePool.empty(
            8, 2, 128, page_tokens=4, key_bpw=4, value_bpw=4, device="cuda"
        )
        k4_fake = torch.empty(1, 4, 2, 128, device="cuda", dtype=torch.bfloat16)
        freeze_trellis_kv_pages_(
            k4_fake,
            torch.empty_like(k4_fake),
            pool4_fake,
            torch.empty(1, device="cuda", dtype=torch.int32),
        )
        out4_fake, lse4_fake = trellis_attention_decode(
            q_fake, pool4_fake, block_indices=bi_fake, num_blocks=nb_fake, return_lse=True
        )
        assert out4_fake.shape == (sym_b, sym_sq, 8, 128)
        assert lse4_fake.shape == (sym_b, sym_sq, 8)


# ---------------------------------------------------------------------------
# GPU Hardware Tests (Supported NVIDIA CUDA and AMD ROCm GPUs)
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
    k_sqnr = _sqnr_db(k_dec[page_ids.long()].transpose(1, 2), raw_k)
    v_sqnr = _sqnr_db(v_dec[page_ids.long()].transpose(1, 2), raw_v)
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
        ref_out, ref_lse = trellis_kv_attention_reference(q, pool, page_table, num_active)
        assert torch.isfinite(out).all()
        assert torch.isfinite(lse).all()
        assert _cosine_sim(out, ref_out) >= 0.9999
        assert _sqnr_db(out, ref_out) >= 42.0
        assert (lse - ref_lse).abs().max().item() <= 0.05


@pytest.mark.gpu
@_REQUIRE_TRELLIS_KV_GPU
@pytest.mark.parametrize("page_tokens", [4, 16, 32, 64])
@pytest.mark.parametrize("head_dim", [128, 256])
def test_trellis_page_sizes_and_sub_64_token_batches(page_tokens: int, head_dim: int) -> None:
    """Verify page_tokens={4, 16, 32, 64}, sub-group freeze batches, and partial tiles."""
    dev = torch.device("cuda")
    # Single page with kv_heads=1 exercises sub-group (< 8 tokens for page_tokens=4) tail masking!
    pool1 = TrellisKVPagePool.empty(
        3, 1, head_dim, page_tokens=page_tokens, key_bpw=4, value_bpw=4, device=dev
    )
    _fill_poison(pool1)
    rk1, rv1 = _make_structured_kv(
        1, 1, page_tokens, head_dim, device=dev, dtype=torch.bfloat16, seed=101
    )
    freeze_trellis_kv_pages_(rk1, rv1, pool1, torch.tensor([2], dtype=torch.int32, device=dev))
    assert torch.isnan(pool1.key_scale[:2]).all()
    assert torch.isnan(pool1.value_scale[:2]).all()
    q1 = _make_peaky_query(rk1, 1, 3, 1, seed=102)
    pt1 = torch.tensor([[2]], dtype=torch.int32, device=dev)
    np1 = torch.tensor([1], dtype=torch.int32, device=dev)
    out1, lse1 = trellis_attention_decode(q1, pool1, pt1, np1, return_lse=True)
    ref1, rlse1 = trellis_kv_attention_reference(q1, pool1, pt1, np1)
    assert _cosine_sim(out1, ref1) >= 0.9998
    assert (lse1 - rlse1).abs().max().item() <= 0.05

    # Multi-page non-64-aligned active token count (e.g., 5 pages * 4 = 20 tokens)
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
        ref, rlse = trellis_kv_attention_reference(q, pool, pt, npages)
        assert _cosine_sim(out, ref) >= 0.9999
        assert (lse - rlse).abs().max().item() <= 0.05


@pytest.mark.gpu
@_REQUIRE_TRELLIS_KV_GPU
@pytest.mark.parametrize(
    ("head_dim", "kv_heads", "q_heads", "page_tokens"),
    [
        (256, 2, 24, 64),  # Qwen 3.8/4 QSA (G=12, D=256)
        (256, 2, 24, 4),  # 4-token micro-page (1 sparse block/page, D=256)
        (128, 8, 24, 32),  # Inkling 2 Mini (G=3, D=128)
        (128, 2, 8, 16),  # Small pages (16 tok = 4 blocks/page)
        (128, 2, 8, 4),  # 4-token micro-page (1 sparse block/page, D=128)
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

    # Inject a few invalid / OOB block indices + selected live-tail blocks
    np_sparse = torch.full(
        (batch,), 10 if use_page_table else num_pool_pages, dtype=torch.int32, device=dev
    )
    frozen_blks = int(np_sparse[0].item()) * blks4_per_page
    bi[..., 0] = -1
    bi[..., 1] = frozen_blks + 1
    bi[..., 2] = frozen_blks + 4
    bi[..., -1] = 999999
    num_blocks = torch.tensor([37, 13], dtype=torch.int32, device=dev)

    q = _make_peaky_query(rk, batch, q_heads, seq_q, seed=203)
    tk = torch.randn(
        (batch, 48, kv_heads, head_dim), generator=gen, device=dev, dtype=torch.bfloat16
    )
    tv = torch.randn(
        (batch, 48, kv_heads, head_dim), generator=gen, device=dev, dtype=torch.bfloat16
    )
    tl = torch.tensor([29, 0], dtype=torch.int32, device=dev)
    sinks = torch.randn((q_heads,), generator=gen, device=dev, dtype=torch.float32) * 0.5

    out, lse = trellis_attention_decode(
        q,
        pool,
        pt,
        np_sparse,
        block_indices=bi,
        num_blocks=num_blocks,
        tail_key=tk,
        tail_value=tv,
        tail_len=tl,
        sinks=sinks,
        is_causal=True,
        return_lse=True,
    )
    ref_out, ref_lse = trellis_kv_attention_reference(
        q,
        pool,
        pt,
        np_sparse,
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
    ref_out, ref_lse = trellis_kv_attention_reference(q, pool, pt, npages, sinks=sinks_mod)

    assert _cosine_sim(out[0], ref_out[0]) >= 0.9998
    assert (lse[0] - ref_lse[0]).abs().max().item() <= 0.06
    # Batch 1 has zero visible keys: output must be 0, finite sink LSE == sink, -inf sink == -inf
    assert (out[1] == 0.0).all()
    assert torch.allclose(
        lse[1, :, :-1], sinks_mod[:-1].to(torch.float32)[None, :].expand(4, q_heads - 1), atol=1e-4
    )
    assert torch.isneginf(lse[1, :, -1]).all()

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
        lse_e[0, :, :-1],
        sinks_mod[:-1].to(torch.float32)[None, :].expand(4, q_heads - 1),
        atol=1e-4,
    )
    assert torch.isneginf(lse_e[0, :, -1]).all()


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
        (batch, tail_cap, kv_heads, head_dim), generator=gen, device=dev, dtype=torch.bfloat16
    )
    tv_base = torch.randn(
        (batch, tail_cap, kv_heads, head_dim), generator=gen, device=dev, dtype=torch.bfloat16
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
    ref_out, ref_lse = trellis_kv_attention_reference(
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
            (batch, 160, kv_heads, head_dim), generator=gen, device=dev, dtype=torch.bfloat16
        )
        tv = torch.randn(
            (batch, 160, kv_heads, head_dim), generator=gen, device=dev, dtype=torch.bfloat16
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
    ref_out, ref_lse = trellis_kv_attention_reference(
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
    ref_out, ref_lse = trellis_kv_attention_reference(q, pool, page_table, num_pages)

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
    assert out_b0.shape == (0, 8, q_heads, head_dim)
    assert lse_b0.shape == (0, 8, q_heads)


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
        tk = torch.randn((1, 32, kv_heads, head_dim), device=dev, dtype=torch.bfloat16)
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
        np_in: torch.Tensor,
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
            np_in,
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
    np_c = torch.tensor([4], dtype=torch.int32, device=dev)
    bi_c = torch.arange(0, 32, 2, dtype=torch.int32, device=dev).unsqueeze(0)
    nb_c = torch.tensor([16], dtype=torch.int32, device=dev)
    tk_c = torch.randn((1, 32, kv_heads, head_dim), device=dev, dtype=torch.bfloat16)
    tv_c = torch.randn_like(tk_c)
    tl_c = torch.tensor([17], dtype=torch.int32, device=dev)
    sinks_c = torch.randn((q_heads,), device=dev, dtype=torch.float32)
    pids_c = torch.tensor([0, 2, 5, 7], dtype=torch.int32, device=dev)

    out_c1, lse_c1 = compiled_step(
        raw_k2, raw_v2, pids_c, q_c1, pt_c, np_c, bi_c, nb_c, tk_c, tv_c, tl_c, sinks_c
    )
    out_c2, lse_c2 = compiled_step(
        raw_k2, raw_v2, pids_c, q_c2, pt_c, np_c, bi_c, nb_c, tk_c, tv_c, tl_c, sinks_c
    )
    assert counter.frame_count == 1
    ref_c2, ref_lse_c2 = trellis_attention_decode(
        q_c2,
        pool_c,
        pt_c,
        np_c,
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
    tk_c = torch.randn((1, 32, kv_heads, head_dim), device=dev, dtype=torch.bfloat16)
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
            np_g,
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
    kz = torch.zeros((2, 64, 2, 128), device=dev, dtype=torch.bfloat16)
    vz = torch.zeros_like(kz)
    freeze_trellis_kv_pages_(kz, vz, pool, torch.tensor([0, 1], dtype=torch.int32, device=dev))
    q = torch.randn((1, 4, 8, 128), device=dev, dtype=torch.bfloat16)
    pt = torch.tensor([[0, 99, 1, 99]], dtype=torch.int32, device=dev)[:, ::2]
    np_t = torch.tensor([2], dtype=torch.int32, device=dev)
    sinks = torch.randn((16,), device=dev, dtype=torch.float32)[::2]
    out, lse = trellis_attention_decode(q, pool, pt, np_t, sinks=sinks, return_lse=True)
    ref, rlse = trellis_kv_attention_reference(q, pool, pt, np_t, sinks=sinks)
    assert torch.isfinite(out).all()
    assert torch.isfinite(lse).all()
    assert torch.allclose(out.float(), ref.float(), atol=1e-4)
    assert torch.allclose(lse, rlse, atol=1e-4)

    # Sinks autograd and negated-view rejection
    with pytest.raises(RuntimeError, match="inference-only"):
        trellis_attention_decode(q, pool, pt, np_t, sinks=sinks.clone().requires_grad_(True))
    with pytest.raises(ValueError, match="negated or conjugated"):
        trellis_attention_decode(q, pool, pt, np_t, sinks=torch._neg_view(sinks))

    # Strided outer-dim freeze inputs and interleaved q_and_gate[..., 0, :] query view
    k_strided = torch.randn((2, 2, 64, 128), device=dev, dtype=torch.bfloat16).transpose(1, 2)
    v_strided = torch.randn((2, 2, 64, 128), device=dev, dtype=torch.bfloat16).transpose(1, 2)
    freeze_trellis_kv_pages_(
        k_strided, v_strided, pool, torch.tensor([2, 3], dtype=torch.int32, device=dev)
    )
    pt2 = torch.tensor([[2, 3]], dtype=torch.int32, device=dev)
    q_and_gate = torch.randn((1, 4, 8, 2, 128), device=dev, dtype=torch.bfloat16)
    q_interleaved = q_and_gate[..., 0, :]
    out2, lse2 = trellis_attention_decode(q_interleaved, pool, pt2, np_t, return_lse=True)
    ref2, rlse2 = trellis_kv_attention_reference(q_interleaved, pool, pt2, np_t)
    assert _cosine_sim(out2, ref2) >= 0.9999
    assert (lse2 - rlse2).abs().max().item() <= 0.05

    # Sparse decode with empty page_table [B, 0] and positive num_blocks (sinks-only & tail-only)
    empty_pt = torch.empty((1, 0), dtype=torch.int32, device=dev)
    bi_pos = torch.tensor([[0, 1, 2, 3]], dtype=torch.int32, device=dev)
    nb_pos = torch.tensor([4], dtype=torch.int32, device=dev)
    out_ep, lse_ep = trellis_attention_decode(
        q, pool, empty_pt, block_indices=bi_pos, num_blocks=nb_pos, sinks=sinks, return_lse=True
    )
    ref_ep, rlse_ep = trellis_kv_attention_reference(
        q, pool, empty_pt, block_indices=bi_pos, num_blocks=nb_pos, sinks=sinks
    )
    assert (out_ep == 0.0).all()
    assert torch.allclose(lse_ep, rlse_ep, atol=1e-4)
    assert torch.equal(out_ep, ref_ep)

    tk = torch.randn((1, 16, 2, 128), device=dev, dtype=torch.bfloat16)
    tv = torch.randn_like(tk)
    tl = torch.tensor([11], dtype=torch.int32, device=dev)
    np_zero = torch.tensor([0], dtype=torch.int32, device=dev)
    out_ept, lse_ept = trellis_attention_decode(
        q,
        pool,
        empty_pt,
        np_zero,
        block_indices=bi_pos,
        num_blocks=nb_pos,
        tail_key=tk,
        tail_value=tv,
        tail_len=tl,
        sinks=sinks,
        return_lse=True,
    )
    ref_ept, rlse_ept = trellis_kv_attention_reference(
        q,
        pool,
        empty_pt,
        np_zero,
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
        (8192.0 * signs_256).view(1, 1, 1, 256).expand(1, 16, 1, 256).to(torch.float16).contiguous()
    )
    v_fp16_hi = k_fp16_hi.clone()
    freeze_trellis_kv_pages_(
        k_fp16_hi, v_fp16_hi, pool_hi, torch.tensor([0], dtype=torch.int32, device=dev)
    )
    assert torch.isfinite(pool_hi.key_scale[0]).all()
    assert torch.isfinite(pool_hi.value_scale[0]).all()
    assert (pool_hi.key_scale[0] > 0.0).all()

    k_bf16_ext = (
        (1e10 * signs_256).view(1, 1, 1, 256).expand(1, 16, 1, 256).to(torch.bfloat16).contiguous()
    )
    v_bf16_ext = (
        (1e-10 * signs_256).view(1, 1, 1, 256).expand(1, 16, 1, 256).to(torch.bfloat16).contiguous()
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
    ref_hi, rlse_hi = trellis_kv_attention_reference(q_hi, pool_hi, pt_hi, np_hi)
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
    tk = torch.randn((1, 32, 2, 128), device=dev1, dtype=torch.bfloat16)
    tv = torch.randn_like(tk)
    tl = torch.tensor([17], dtype=torch.int32, device=dev1)
    sinks = torch.randn((8,), device=dev1, dtype=torch.float32)

    out, lse = trellis_attention_decode(
        q, pool, pt, np_t, tail_key=tk, tail_value=tv, tail_len=tl, sinks=sinks, return_lse=True
    )
    assert torch.cuda.current_device() == 0
    ref, rlse = trellis_kv_attention_reference(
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
    tk = torch.randn((1, 16, 2, 128), device=dev, dtype=torch.bfloat16)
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
        ref, rlse = trellis_kv_attention_reference(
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
        torch.tensor([2], dtype=torch.int32, device=dev),
        block_indices=torch.tensor([[0, 4, 5, -1, 99]], dtype=torch.int32, device=dev),
        num_blocks=torch.tensor([5], dtype=torch.int32, device=dev),
        with_tail=True,
    )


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

    out_3d, lse_3d = trellis_attention_decode(
        q,
        pool,
        pt,
        block_indices=bi_3d,
        num_blocks=nb_2d,
        query_offset=64,
        is_causal=True,
        return_lse=True,
    )
    assert out_3d.shape == q.shape
    assert out_3d.device.type == "meta"
    assert lse_3d.shape == (2, 4, 8)
    assert lse_3d.dtype == torch.float32

    out_4d = trellis_attention_decode(
        q,
        pool,
        None,
        block_indices=bi_4d,
        num_blocks=nb_2d,
        query_offset=q_off,
        is_causal=False,
        window_left=32,
        window_right=8,
    )
    assert out_4d.shape == q.shape
    assert out_4d.device.type == "meta"

    # Disambiguate Q == Hkv (2 == 2): num_blocks ndim selects shared-per-head vs per-query.
    q_eq = torch.empty((2, 2, 8, 128), dtype=torch.bfloat16, device=meta)
    bi_ambig = torch.empty((2, 2, 16), dtype=torch.int32, device=meta)
    nb_1d = torch.empty((2,), dtype=torch.int32, device=meta)
    nb_2d_eq = torch.empty((2, 2), dtype=torch.int32, device=meta)
    assert (
        trellis_attention_decode(q_eq, pool, pt, block_indices=bi_ambig, num_blocks=nb_1d).shape
        == q_eq.shape
    )
    assert (
        trellis_attention_decode(q_eq, pool, pt, block_indices=bi_ambig, num_blocks=nb_2d_eq).shape
        == q_eq.shape
    )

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
        out_f, lse_f = trellis_attention_decode(
            q_f,
            pool_f,
            pt_f,
            block_indices=bi_f,
            num_blocks=nb_f,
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
            trellis_attention_decode(
                q, pool, pt, block_indices=bi_3d, num_blocks=nb_2d, query_offset=0
            )

    with pytest.raises(ValueError, match="query_offset is only supported"):
        trellis_attention_decode(q, pool, pt, np_1d, query_offset=0)
    with pytest.raises(ValueError, match="query_offset must be >= 0"):
        trellis_attention_decode(
            q, pool, pt, block_indices=bi_3d, num_blocks=nb_2d, query_offset=-1
        )
    with pytest.raises(TypeError, match="query_offset must be an integer"):
        trellis_attention_decode(
            q, pool, pt, block_indices=bi_3d, num_blocks=nb_2d, query_offset=True
        )
    with pytest.raises(ValueError, match="query_offset must have shape"):
        trellis_attention_decode(
            q,
            pool,
            pt,
            block_indices=bi_3d,
            num_blocks=nb_2d,
            query_offset=torch.empty((2, 1), dtype=torch.int32, device=dev),
        )
    with pytest.raises(ValueError, match="query_offset must use int32"):
        trellis_attention_decode(
            q,
            pool,
            pt,
            block_indices=bi_3d,
            num_blocks=nb_2d,
            query_offset=torch.empty((2,), dtype=torch.int64, device=dev),
        )
    with pytest.raises(ValueError, match="query_offset must be contiguous"):
        trellis_attention_decode(
            q,
            pool,
            pt,
            block_indices=bi_3d,
            num_blocks=nb_2d,
            query_offset=torch.empty((4,), dtype=torch.int32, device=dev)[::2],
        )
    with pytest.raises(ValueError, match="2-D num_blocks must have shape"):
        trellis_attention_decode(
            q,
            pool,
            pt,
            block_indices=bi_3d,
            num_blocks=torch.empty((2, 3), dtype=torch.int32, device=dev),
        )
    with pytest.raises(ValueError, match="2-D num_blocks last dimension must be contiguous"):
        trellis_attention_decode(
            q,
            pool,
            pt,
            block_indices=bi_3d,
            num_blocks=torch.empty((2, 8), dtype=torch.int32, device=dev)[:, ::2],
        )
    with pytest.raises(ValueError, match=r"2 dims .* or 3 dims"):
        trellis_attention_decode(
            q,
            pool,
            pt,
            block_indices=bi_4d,
            num_blocks=torch.empty((2,), dtype=torch.int32, device=dev),
        )
    with pytest.raises(ValueError, match=r"3 dims .* or 4 dims"):
        trellis_attention_decode(
            q,
            pool,
            pt,
            block_indices=torch.empty((2, 16), dtype=torch.int32, device=dev),
            num_blocks=nb_2d,
        )
    with pytest.raises(ValueError, match="3-D per-query block_indices must have shape"):
        trellis_attention_decode(
            q,
            pool,
            pt,
            block_indices=torch.empty((2, 3, 16), dtype=torch.int32, device=dev),
            num_blocks=nb_2d,
        )
    with pytest.raises(ValueError, match="4-D per-query block_indices must have shape"):
        trellis_attention_decode(
            q,
            pool,
            pt,
            block_indices=torch.empty((2, 4, 1, 16), dtype=torch.int32, device=dev),
            num_blocks=nb_2d,
        )
    with pytest.raises(ValueError, match="query_offsets and query_offset_scalar must not both"):
        torch.ops.piper_kernels.trellis_attention_decode.default(
            q,
            *pool.buffers(),
            pt,
            None,
            bi_3d,
            nb_2d,
            None,
            None,
            None,
            None,
            None,
            True,
            0,
            -1,
            -1,
            q_off,
            16,
        )


@pytest.mark.gpu
@_REQUIRE_TRELLIS_KV_GPU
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
    blks_per_page = page_tokens // _SPARSE_BLOCK_TOKENS
    total_blks = num_pages * blks_per_page
    q_heads = kv_heads * gqa
    pool = TrellisKVPagePool.empty(
        num_pages, kv_heads, head_dim, page_tokens=page_tokens, key_bpw=4, value_bpw=4, device=dev
    )
    # Poison page 0 to ensure invalid/masked block IDs never read page 0.
    pool.key_scale[0].fill_(float("nan"))
    pool.value_scale[0].fill_(float("nan"))
    valid_pids = torch.arange(1, num_pages, dtype=torch.int32, device=dev)
    k_raw, v_raw = _make_structured_kv(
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

    q = _make_peaky_query(k_raw, batch, q_heads, seq_q, seed=109)
    tk = torch.randn((batch, 12, kv_heads, head_dim), device=dev, dtype=torch.bfloat16)
    tv = torch.randn_like(tk)
    tl = torch.tensor([9, 0], dtype=torch.int32, device=dev)
    sinks = torch.randn((q_heads,), device=dev, dtype=torch.float32) * 0.5
    q_off_tensor = torch.tensor([total_blks * 4 - seq_q - 2, 10], dtype=torch.int32, device=dev)

    # 1. Tensor query_offset + causal + sliding window_left + live tail + sinks
    np_sp = torch.full((batch,), num_pages, dtype=torch.int32, device=dev)
    out, lse = trellis_attention_decode(
        q,
        pool,
        pt,
        np_sp,
        block_indices=bi,
        num_blocks=nb,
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
    assert _cosine_sim(out, ref) >= 0.999
    assert (lse - rlse).abs().max().item() <= 0.08

    # 2. Scalar query_offset + physical addressing (page_table=None) + window_right (non-causal)
    bi_phys = torch.where(bi < blks_per_page, blks_per_page, bi)  # avoid poisoned page 0
    out_p, lse_p = trellis_attention_decode(
        q,
        pool,
        None,
        block_indices=bi_phys,
        num_blocks=nb,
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
        is_causal=False,
        window_left=48,
        window_right=5,
        query_offset=blks_per_page * 4 + 3,
    )
    valid_rows = torch.isfinite(rlse_p)
    assert torch.equal(torch.isfinite(lse_p), valid_rows)
    if valid_rows.any():
        assert _cosine_sim(out_p[valid_rows], ref_p[valid_rows]) >= 0.999
        assert (lse_p[valid_rows] - rlse_p[valid_rows]).abs().max().item() <= 0.08
    if (~valid_rows).any():
        assert (out_p[~valid_rows] == 0.0).all()
        assert (lse_p[~valid_rows] == -float("inf")).all()


@pytest.mark.gpu
@_REQUIRE_TRELLIS_KV_GPU
def test_trellis_sparse_q_eq_hkv_disambiguation_and_shared_route_causal_offset() -> None:
    """Verify Q==Hkv route disambiguation, open 4-token block causal masking, and shared+offset."""
    dev = torch.device("cuda")
    torch.manual_seed(202)
    kv_heads, gqa, head_dim, page_tokens = 2, 4, 128, 16
    q_heads = kv_heads * gqa
    num_pages = 4
    pool = TrellisKVPagePool.empty(
        num_pages, kv_heads, head_dim, page_tokens=page_tokens, key_bpw=4, value_bpw=4, device=dev
    )
    k_raw, v_raw = _make_structured_kv(
        num_pages, kv_heads, page_tokens, head_dim, device=dev, dtype=torch.bfloat16, seed=203
    )
    freeze_trellis_kv_pages_(
        k_raw, v_raw, pool, torch.arange(num_pages, dtype=torch.int32, device=dev)
    )

    # 1. Q == Hkv == 2 with identical 3-D block_indices [B=1, 2, K=4]:
    #    num_blocks [1] -> per-KV-head shared across queries; num_blocks [1, 2] -> per-query shared.
    q = _make_peaky_query(k_raw, 1, q_heads, 2, seed=204)
    bi = torch.tensor([[[0, 1, 2, 3], [8, 9, 10, 11]]], dtype=torch.int32, device=dev)
    out_ph, lse_ph = trellis_attention_decode(
        q,
        pool,
        None,
        block_indices=bi,
        num_blocks=torch.tensor([4], dtype=torch.int32, device=dev),
        return_lse=True,
    )
    ref_ph, rlse_ph = trellis_kv_attention_reference(
        q, pool, None, block_indices=bi, num_blocks=torch.tensor([4], dtype=torch.int32, device=dev)
    )
    out_pq, lse_pq = trellis_attention_decode(
        q,
        pool,
        None,
        block_indices=bi,
        num_blocks=torch.tensor([[4, 4]], dtype=torch.int32, device=dev),
        return_lse=True,
    )
    ref_pq, rlse_pq = trellis_kv_attention_reference(
        q,
        pool,
        None,
        block_indices=bi,
        num_blocks=torch.tensor([[4, 4]], dtype=torch.int32, device=dev),
    )
    assert _cosine_sim(out_ph, ref_ph) >= 0.9999
    assert (lse_ph - rlse_ph).abs().max().item() <= 0.05
    assert _cosine_sim(out_pq, ref_pq) >= 0.9999
    assert (lse_pq - rlse_pq).abs().max().item() <= 0.05
    assert not torch.allclose(out_ph, out_pq, atol=1e-2)

    # 2. Shared 1-D num_blocks [B] + 2-D block_indices [B, K] with seq_q=4 and query_offset=5:
    #    block 1 holds tokens 4..7, so q=0..3 (pos 5..8) see 2, 3, 4, 4 tokens of block 1.
    q4 = _make_peaky_query(k_raw, 1, q_heads, 4, seed=205)
    bi_shared = torch.tensor([[0, 1, 2]], dtype=torch.int32, device=dev)
    nb_shared = torch.tensor([3], dtype=torch.int32, device=dev)
    out_s, lse_s = trellis_attention_decode(
        q4,
        pool,
        None,
        block_indices=bi_shared,
        num_blocks=nb_shared,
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
        is_causal=True,
        query_offset=5,
    )
    assert _cosine_sim(out_s, ref_s) >= 0.9999
    assert (lse_s - rlse_s).abs().max().item() <= 0.05

    # 3. Negative per-batch tensor query_offset masks all blocks cleanly (0.0 / -inf).
    neg_off = torch.tensor([-10], dtype=torch.int32, device=dev)
    out_neg, lse_neg = trellis_attention_decode(
        q4,
        pool,
        None,
        block_indices=bi_shared,
        num_blocks=nb_shared,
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
        kh, vh = _make_structured_kv(
            2, 2, 16, 256, device=dev, dtype=torch.bfloat16, seed=210 + bpw
        )
        freeze_trellis_kv_pages_(
            kh, vh, pool_hi, torch.tensor([0, 1], dtype=torch.int32, device=dev)
        )
        qh = _make_peaky_query(kh, 1, 16, 4, seed=220 + bpw)
        bih = torch.randint(0, 8, (1, 4, 6), dtype=torch.int32, device=dev)
        nbh = torch.tensor([[6, 5, 4, 6]], dtype=torch.int32, device=dev)
        oh, lh = trellis_attention_decode(
            qh,
            pool_hi,
            None,
            block_indices=bih,
            num_blocks=nbh,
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
            is_causal=True,
            window_left=16,
            query_offset=20,
        )
        assert _cosine_sim(oh, rh) >= 0.999
        assert (lh - rlh).abs().max().item() <= 0.06


@pytest.mark.gpu
@_REQUIRE_TRELLIS_KV_GPU
def test_trellis_qwen4_qsa_end_to_end_prefill_mtp_and_decode() -> None:  # noqa: PLR0915
    """End-to-end Qwen4 QSA flow: SparseIndexerKeyCache + topk -> TrellisKVPagePool."""
    dev = torch.device("cuda")
    torch.manual_seed(303)
    batch, kv_heads, gqa, head_dim, page_tokens = 1, 2, 6, 256, 64
    q_heads = kv_heads * gqa
    k_group = 4
    top_k = 16
    h_idx, d_idx = 4, 128

    num_pages = 4  # 256 tokens = 64 4-token blocks
    pool = TrellisKVPagePool.empty(
        num_pages, kv_heads, head_dim, page_tokens=page_tokens, key_bpw=4, value_bpw=4, device=dev
    )
    idx_cache = SparseIndexerKeyCache.empty(
        batch_size=batch,
        max_blocks=num_pages * (page_tokens // k_group) + 8,
        head_dim=d_idx,
        k_group=k_group,
        rope_dim=64,
        device=dev,
        dtype=torch.int8,
    )

    with torch.inference_mode():
        # Stage 1: Chunked sparse prefill — freeze 2 full pages (128 tokens) first, then route Q=16
        # queries at positions 112..127 using sparse_indexer_topk + open-group block + query_offset.
        k_pre, v_pre = _make_structured_kv(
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
            k_group=k_group,
            is_causal=True,
            query_offset=q_off_pre,
            num_key_blocks=num_idx_blks,
            key_scales=idx_cache.key_scales,
        )
        # Append each query's own 4-token group block so open-group causal tokens are included.
        own_blk = (
            (torch.arange(q_chunk, device=dev, dtype=torch.int32) + q_off_pre) // k_group
        ).view(1, q_chunk, 1)
        blk_ids_full = torch.cat([blk_ids, own_blk], dim=-1)
        blk_cnts_full = blk_cnts + 1
        # Place own_blk at position blk_cnts when blk_cnts < top_k (here all 16 slots are full).
        q_pre = _make_peaky_query(k_pre, batch, q_heads, q_chunk, seed=305)
        pt = torch.tensor([[0, 1, 2, 3]], dtype=torch.int32, device=dev)
        out_pre, lse_pre = trellis_attention_decode(
            q_pre,
            pool,
            pt,
            block_indices=blk_ids_full,
            num_blocks=blk_cnts_full,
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
            is_causal=True,
            query_offset=q_off_pre,
        )
        assert _cosine_sim(out_pre, ref_pre) >= 0.999
        assert (lse_pre - rlse_pre).abs().max().item() <= 0.06

        # Stage 2: Sparse MTP verify (Q=4 speculative tokens in live tail; commit=False -> accept 2)
        q_mtp_idx = torch.randn((batch, 4, h_idx, d_idx), device=dev, dtype=torch.bfloat16)
        raw_mtp_k = torch.randn((batch, 4, d_idx), device=dev, dtype=torch.bfloat16)
        spec_blks = update_sparse_indexer_keys_(
            raw_mtp_k, idx_cache, cos=cos[:, :4], sin=sin[:, :4], commit=False
        )
        mtp_ids, mtp_cnts = sparse_indexer_topk(
            q_mtp_idx,
            idx_cache.pooled_keys,
            top_k=top_k,
            k_group=k_group,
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
        q_mtp = _make_peaky_query(k_pre, batch, q_heads, 4, seed=306)
        out_mtp, lse_mtp = trellis_attention_decode(
            q_mtp,
            pool,
            pt,
            np_pre,
            block_indices=mtp_ids,
            num_blocks=mtp_cnts,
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
            tail_key=tail_k,
            tail_value=tail_v,
            tail_len=tail_len,
            is_causal=True,
        )
        assert _cosine_sim(out_mtp, ref_mtp) >= 0.999
        assert (lse_mtp - rlse_mtp).abs().max().item() <= 0.06

        # Commit 2 accepted MTP tokens and run single-token decode (Q=1).
        update_sparse_indexer_keys_(
            raw_mtp_k,
            idx_cache,
            cos=cos[:, :4],
            sin=sin[:, :4],
            valid_tokens=torch.tensor([2], dtype=torch.int32, device=dev),
            commit=True,
        )
        q_dec_idx = torch.randn((batch, 1, h_idx, d_idx), device=dev, dtype=torch.bfloat16)
        dec_ids, dec_cnts = sparse_indexer_topk(
            q_dec_idx,
            idx_cache.pooled_keys,
            top_k=top_k,
            k_group=k_group,
            is_causal=True,
            query_offset=130,
            num_key_blocks=num_idx_blks,
            key_scales=idx_cache.key_scales,
        )
        q_dec = _make_peaky_query(k_pre, batch, q_heads, 1, seed=307)
        out_dec, lse_dec = trellis_attention_decode(
            q_dec,
            pool,
            pt,
            np_pre,
            block_indices=dec_ids,
            num_blocks=dec_cnts,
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
            tail_key=tail_k,
            tail_value=tail_v,
            tail_len=torch.tensor([3], dtype=torch.int32, device=dev),
            is_causal=True,
        )
        assert _cosine_sim(out_dec, ref_dec) >= 0.999
        assert (lse_dec - rlse_dec).abs().max().item() <= 0.06


@pytest.mark.gpu
@_REQUIRE_TRELLIS_KV_GPU
def test_trellis_per_query_sparse_compile_and_opcheck() -> None:
    """Verify opcheck and fullgraph dynamic torch.compile for per-query sparse + query_offset."""
    dev = torch.device("cuda:0")
    torch.manual_seed(404)
    with torch.inference_mode():
        pool = TrellisKVPagePool.empty(
            8, 2, 256, page_tokens=64, key_bpw=4, value_bpw=4, device=dev
        )
        k_raw, v_raw = _make_structured_kv(
            8, 2, 64, 256, device=dev, dtype=torch.bfloat16, seed=405
        )
        freeze_trellis_kv_pages_(k_raw, v_raw, pool, torch.arange(8, dtype=torch.int32, device=dev))
        pt = torch.arange(8, dtype=torch.int32, device=dev).unsqueeze(0).expand(2, -1).contiguous()
        q = _make_peaky_query(k_raw, 2, 16, 4, seed=406)
        bi = torch.randint(0, 128, (2, 4, 20), dtype=torch.int32, device=dev)
        nb = torch.full((2, 4), 20, dtype=torch.int32, device=dev)
        q_off = torch.tensor([120, 96], dtype=torch.int32, device=dev)
        tk = torch.randn((2, 16, 2, 256), device=dev, dtype=torch.bfloat16)
        tv = torch.randn_like(tk)
        tl = torch.tensor([7, 11], dtype=torch.int32, device=dev)
        np_t = torch.full((2,), 8, dtype=torch.int32, device=dev)
        sinks = torch.randn((16,), device=dev, dtype=torch.float32)

        res_t = torch.library.opcheck(
            torch.ops.piper_kernels.trellis_attention_decode.default,
            (
                q,
                *pool.buffers(),
                pt,
                np_t,
                bi,
                nb,
                tk,
                tv,
                tl,
                sinks,
                None,
                True,
                0,
                64,
                -1,
                q_off,
                -1,
            ),
            test_utils=_OPCHECK_UTILS,
        )
        assert set(res_t.values()) == {"SUCCESS"}

        res_s = torch.library.opcheck(
            torch.ops.piper_kernels.trellis_attention_decode.default,
            (
                q,
                *pool.buffers(),
                pt,
                None,
                bi,
                nb,
                None,
                None,
                None,
                None,
                None,
                True,
                0,
                -1,
                -1,
                None,
                100,
            ),
            test_utils=_OPCHECK_UTILS,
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
            return trellis_attention_decode(
                q_in,
                pool,
                pt,
                np_t,
                block_indices=bi_in,
                num_blocks=nb_in,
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
            tail_key=tk,
            tail_value=tv,
            tail_len=tl,
            sinks=sinks,
            is_causal=True,
            window_left=64,
            query_offset=q_off,
        )
        assert _cosine_sim(out_c4, ref_c4) >= 0.999
        assert (lse_c4 - rlse_c4).abs().max().item() <= 0.06
        q6 = _make_peaky_query(k_raw, 2, 16, 6, seed=407)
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
            tail_key=tk,
            tail_value=tv,
            tail_len=tl,
            sinks=sinks,
            is_causal=True,
            window_left=64,
            query_offset=q_off,
        )
        assert _cosine_sim(out_c6, ref_c6) >= 0.999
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
            return trellis_attention_decode(
                q_in,
                pool,
                pt,
                block_indices=bi_in,
                num_blocks=nb_in,
                is_causal=True,
                query_offset=off_s,
                return_lse=True,
            )

        out_s1, lse_s1 = _compiled_sparse_scalar_off(q, bi, nb, 64)
        out_s2, lse_s2 = _compiled_sparse_scalar_off(q6, bi6, nb6, 96)
        ref_s1, rlse_s1 = trellis_kv_attention_reference(
            q, pool, pt, block_indices=bi, num_blocks=nb, is_causal=True, query_offset=64
        )
        ref_s2, rlse_s2 = trellis_kv_attention_reference(
            q6, pool, pt, block_indices=bi6, num_blocks=nb6, is_causal=True, query_offset=96
        )
        assert _cosine_sim(out_s1, ref_s1) >= 0.999
        assert (lse_s1 - rlse_s1).abs().max().item() <= 0.06
        assert _cosine_sim(out_s2, ref_s2) >= 0.999
        assert (lse_s2 - rlse_s2).abs().max().item() <= 0.06
        assert counter_s.frame_count == 1


@pytest.mark.gpu
@_REQUIRE_TRELLIS_KV_GPU
def test_trellis_per_query_sparse_graph_replay_and_non_current_gpu() -> None:
    """Verify CUDA/HIP Graph multi-replay and non-current GPU execution for per-query sparse."""
    dev = torch.device("cuda:0")
    torch.manual_seed(408)
    pool = TrellisKVPagePool.empty(8, 2, 256, page_tokens=64, key_bpw=4, value_bpw=4, device=dev)
    k_raw, v_raw = _make_structured_kv(8, 2, 64, 256, device=dev, dtype=torch.bfloat16, seed=409)
    freeze_trellis_kv_pages_(k_raw, v_raw, pool, torch.arange(8, dtype=torch.int32, device=dev))
    pt = torch.arange(8, dtype=torch.int32, device=dev).unsqueeze(0).expand(2, -1).contiguous()
    q = _make_peaky_query(k_raw, 2, 16, 4, seed=410)
    bi_g = torch.randint(0, 128, (2, 4, 20), dtype=torch.int32, device=dev)
    nb_g = torch.full((2, 4), 20, dtype=torch.int32, device=dev)
    off_g = torch.tensor([120, 96], dtype=torch.int32, device=dev)
    out_g = torch.empty_like(q)
    lse_g = torch.empty((2, 4, 16), dtype=torch.float32, device=dev)

    with torch.inference_mode():
        for _ in range(2):
            trellis_attention_decode(
                q,
                pool,
                pt,
                block_indices=bi_g,
                num_blocks=nb_g,
                is_causal=True,
                window_left=64,
                query_offset=off_g,
                return_lse=True,
            )
        torch.cuda.synchronize(dev)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            o_cap, l_cap = trellis_attention_decode(
                q,
                pool,
                pt,
                block_indices=bi_g,
                num_blocks=nb_g,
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
                is_causal=True,
                window_left=64,
                query_offset=off_g,
            )
            valid_g = torch.isfinite(rlse_g)
            assert torch.equal(torch.isfinite(lse_g), valid_g)
            assert _cosine_sim(out_g[valid_g], ref_g[valid_g]) >= 0.999
            assert (lse_g[valid_g] - rlse_g[valid_g]).abs().max().item() <= 0.08

        if torch.cuda.device_count() >= 2:
            torch.cuda.set_device(0)
            dev1 = torch.device("cuda:1")
            pool1 = TrellisKVPagePool.empty(
                4, 2, 128, page_tokens=16, key_bpw=4, value_bpw=4, device=dev1
            )
            k1, v1 = _make_structured_kv(4, 2, 16, 128, device=dev1, dtype=torch.bfloat16, seed=411)
            freeze_trellis_kv_pages_(k1, v1, pool1, torch.arange(4, dtype=torch.int32, device=dev1))
            q1 = _make_peaky_query(k1, 1, 8, 4, seed=412)
            bi1 = torch.randint(0, 16, (1, 4, 8), dtype=torch.int32, device=dev1)
            nb1 = torch.full((1, 4), 8, dtype=torch.int32, device=dev1)
            off1 = torch.tensor([48], dtype=torch.int32, device=dev1)
            out1, lse1 = trellis_attention_decode(
                q1,
                pool1,
                None,
                block_indices=bi1,
                num_blocks=nb1,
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
                is_causal=True,
                query_offset=off1,
            )
            assert _cosine_sim(out1, ref1) >= 0.999
            assert (lse1 - rlse1).abs().max().item() <= 0.06


def _assert_sparse_parity(
    out: torch.Tensor, lse: torch.Tensor, ref: torch.Tensor, rlse: torch.Tensor
) -> None:
    valid = torch.isfinite(rlse)
    assert valid.any()
    assert torch.equal(torch.isfinite(lse), valid)
    assert _cosine_sim(out[valid], ref[valid]) >= 0.999
    assert (lse[valid] - rlse[valid]).abs().max().item() <= 0.08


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

    dup_row = torch.tensor(
        [27, 27, 27, 23, -1, total_blks + 50, 27, 23, 22, -5, 27, 23],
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


@pytest.mark.gpu
@_REQUIRE_TRELLIS_KV_GPU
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
    k_raw, v_raw = _make_structured_kv(
        num_pages, kv_heads, page_tokens, head_dim, device=dev, dtype=torch.bfloat16, seed=502
    )
    freeze_trellis_kv_pages_(
        k_raw, v_raw, pool, torch.arange(num_pages, dtype=torch.int32, device=dev)
    )
    pt = torch.arange(num_pages, dtype=torch.int32, device=dev).unsqueeze(0).expand(batch, -1)
    pt = pt.contiguous()
    q = _make_peaky_query(k_raw, batch, q_heads, seq_q, seed=503)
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
        out, lse = trellis_attention_decode(
            q,
            pool,
            pt,
            np_u,
            block_indices=bi,
            num_blocks=nb,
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
    assert _cosine_sim(out[valid], ref[valid]) >= 0.999
    assert (lse[valid] - rlse[valid]).abs().max().item() <= 0.08
    assert torch.isfinite(rlse[0, 1, :]).all()
    assert _cosine_sim(out[0, 1, :, :], ref[0, 1, :, :]) >= 0.999
    assert (lse[0, 1, :] - rlse[0, 1, :]).abs().max().item() <= 0.08


@pytest.mark.gpu
@_REQUIRE_TRELLIS_KV_GPU
def test_trellis_sparse_block_union_graph_dynamic_overflow_replay() -> None:
    """Verify a single captured graph dynamically switches between union MODE 1 and MODE 0."""
    dev = torch.device("cuda:0")
    torch.manual_seed(511)
    batch, kv_heads, gqa, head_dim, num_pages, page_tokens = 2, 2, 8, 256, 32, 64
    q_heads, total_blks, seq_q, max_blocks = kv_heads * gqa, num_pages * 16, 32, 16

    pool = TrellisKVPagePool.empty(
        num_pages, kv_heads, head_dim, page_tokens=page_tokens, key_bpw=4, value_bpw=4, device=dev
    )
    k_raw, v_raw = _make_structured_kv(
        num_pages, kv_heads, page_tokens, head_dim, device=dev, dtype=torch.bfloat16, seed=512
    )
    freeze_trellis_kv_pages_(
        k_raw, v_raw, pool, torch.arange(num_pages, dtype=torch.int32, device=dev)
    )
    pt = torch.arange(num_pages, dtype=torch.int32, device=dev).unsqueeze(0).expand(batch, -1)
    pt = pt.contiguous()
    q = _make_peaky_query(k_raw, batch, q_heads, seq_q, seed=513)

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
            trellis_attention_decode(
                q,
                pool,
                pt,
                block_indices=bi_g,
                num_blocks=nb_g,
                is_causal=True,
                window_left=512,
                query_offset=off_g,
                return_lse=True,
            )
        torch.cuda.synchronize(dev)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            o_cap, l_cap = trellis_attention_decode(
                q,
                pool,
                pt,
                block_indices=bi_g,
                num_blocks=nb_g,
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
                is_causal=True,
                window_left=512,
                query_offset=off_g,
            )
            valid_s = torch.isfinite(rlse_s)
            assert valid_s.any()
            assert torch.equal(torch.isfinite(lse_g), valid_s)
            assert _cosine_sim(out_g[valid_s], ref_s[valid_s]) >= 0.999
            assert (lse_g[valid_s] - rlse_s[valid_s]).abs().max().item() <= 0.08


@pytest.mark.gpu
@_REQUIRE_TRELLIS_KV_GPU
def test_trellis_sparse_block_union_compile_opcheck_and_1d_mode1() -> None:
    """Verify dynamic torch.compile across Q regimes, opcheck, and 1-D shared MODE 1."""
    dev = torch.device("cuda:0")
    torch.manual_seed(514)
    batch, kv_heads, gqa, num_pages, page_tokens = 2, 2, 8, 32, 64
    q_heads, total_blks, max_blocks = kv_heads * gqa, num_pages * 16, 16

    pool = TrellisKVPagePool.empty(
        num_pages, kv_heads, 256, page_tokens=page_tokens, key_bpw=4, value_bpw=4, device=dev
    )
    k_raw, v_raw = _make_structured_kv(
        num_pages, kv_heads, page_tokens, 256, device=dev, dtype=torch.bfloat16, seed=515
    )
    freeze_trellis_kv_pages_(
        k_raw, v_raw, pool, torch.arange(num_pages, dtype=torch.int32, device=dev)
    )
    pt = torch.arange(num_pages, dtype=torch.int32, device=dev).unsqueeze(0).expand(batch, -1)
    pt = pt.contiguous()
    off_g = torch.tensor([500, 300], dtype=torch.int32, device=dev)

    with torch.inference_mode():
        # 1. Native MODE 1 for 1-D shared sparse routes + query_offset (D=128 & D=256).
        nb_1d = torch.tensor([24, 19], dtype=torch.int32, device=dev)
        off_1d = torch.tensor([600, 420], dtype=torch.int32, device=dev)
        for hd_1d in (128, 256):
            if hd_1d == 128:
                pool_1d = TrellisKVPagePool.empty(
                    16, kv_heads, 128, page_tokens=64, key_bpw=4, value_bpw=4, device=dev
                )
                k128, v128 = _make_structured_kv(
                    16, kv_heads, 64, 128, device=dev, dtype=torch.bfloat16, seed=516
                )
                freeze_trellis_kv_pages_(
                    k128, v128, pool_1d, torch.arange(16, dtype=torch.int32, device=dev)
                )
                pt_1d = (
                    torch.arange(16, dtype=torch.int32, device=dev).expand(batch, -1).contiguous()
                )
                q_1d = _make_peaky_query(k128, batch, q_heads, 129, seed=517)
                bi_1d = torch.randint(0, 256, (batch, 24), dtype=torch.int32, device=dev)
            else:
                pool_1d, pt_1d = pool, pt
                q_1d = _make_peaky_query(k_raw, batch, q_heads, 129, seed=518)
                bi_1d = torch.randint(0, total_blks, (batch, 24), dtype=torch.int32, device=dev)
            out_1d, lse_1d = trellis_attention_decode(
                q_1d,
                pool_1d,
                pt_1d,
                block_indices=bi_1d,
                num_blocks=nb_1d,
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
                is_causal=True,
                window_left=300,
                query_offset=off_1d,
            )
            _assert_sparse_parity(out_1d, lse_1d, ref_1d, rlse_1d)

        # 2. torch.compile(fullgraph=True, dynamic=True) across Q=8 -> Q=32 -> Q=132 -> Q=260.
        counter = CompileCounterWithBackend("inductor")
        base = torch.arange(max_blocks, dtype=torch.int32, device=dev)

        @torch.compile(backend=counter, fullgraph=True, dynamic=True)
        def _compiled_union_dyn(
            q_in: torch.Tensor, bi_in: torch.Tensor, nb_in: torch.Tensor, off_in: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return trellis_attention_decode(
                q_in,
                pool,
                pt,
                block_indices=bi_in,
                num_blocks=nb_in,
                is_causal=True,
                window_left=512,
                query_offset=off_in,
                return_lse=True,
            )

        for dyn_q in (8, 32, 132, 260):
            q_d = _make_peaky_query(k_raw, batch, q_heads, dyn_q, seed=520 + dyn_q)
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
                is_causal=True,
                window_left=512,
                query_offset=off_g,
            )
            _assert_sparse_parity(out_d, lse_d, ref_d, rlse_d)
        assert counter.frame_count == 1

        # 3. opcheck on grouped union + overflow batch.
        q32 = _make_peaky_query(k_raw, batch, q_heads, 32, seed=530)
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
            torch.ops.piper_kernels.trellis_attention_decode.default,
            (
                q32,
                *pool.buffers(),
                pt,
                None,
                bi32,
                nb32,
                None,
                None,
                None,
                None,
                None,
                True,
                0,
                512,
                -1,
                off_g,
                -1,
            ),
            test_utils=_OPCHECK_UTILS,
        )
        assert set(res_u.values()) == {"SUCCESS"}


@pytest.mark.gpu
@_REQUIRE_TRELLIS_KV_GPU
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
    k_raw, v_raw = _make_structured_kv(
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
    q = _make_peaky_query(k_raw, batch, q_heads, seq_q, seed=602 + head_dim)

    with torch.inference_mode():
        # 1. Dense prefill at BLOCK_M=256 (unbounded and causal + sliding window).
        for causal, wl in ((False, None), (True, 192)):
            out_d, lse_d = trellis_attention_decode(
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
            _assert_sparse_parity(out_d, lse_d, ref_d, rlse_d)

        # 2. 1-D shared sparse with causal + sliding window at G_Q=32 (MASK_WORDS=4).
        bi_1d = torch.randint(0, total_blks, (batch, kv_heads, 32), dtype=torch.int32, device=dev)
        nb_1d = torch.full((batch,), 32, dtype=torch.int32, device=dev)
        out_1d, lse_1d = trellis_attention_decode(
            q,
            pool,
            pt,
            block_indices=bi_1d,
            num_blocks=nb_1d,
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
            is_causal=True,
            window_left=200,
            query_offset=200,
        )
        _assert_sparse_parity(out_1d, lse_1d, ref_1d, rlse_1d)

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
        out_2d, lse_2d = trellis_attention_decode(
            q,
            pool,
            pt,
            block_indices=bi_2d,
            num_blocks=nb_2d,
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
            is_causal=True,
            window_left=256,
            query_offset=220,
        )
        _assert_sparse_parity(out_2d, lse_2d, ref_2d, rlse_2d)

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
                out_dup, lse_dup = trellis_attention_decode(
                    q_dup,
                    pool,
                    pt,
                    block_indices=bi_dup,
                    num_blocks=nb_dup,
                    return_lse=True,
                )
                ref_dup, rlse_dup = trellis_kv_attention_reference(
                    q_dup, pool, pt, block_indices=bi_dup, num_blocks=nb_dup
                )
                _assert_sparse_parity(out_dup, lse_dup, ref_dup, rlse_dup)


@pytest.mark.gpu
@_REQUIRE_TRELLIS_KV_GPU
@pytest.mark.parametrize(
    ("per_query", "seq_q", "max_blocks"),
    [
        (False, 20, 12),  # shared-block Triton union path
        (True, 256, 12),  # 32 KB LDS/SMEM hash union
        (True, 16, 1300),  # NVIDIA 64 KB SMEM hash union / RDNA4 Triton bitonic fallback
        (True, 16, 2600),  # > 5120 u_cap forces Triton per-query bitonic union on NVIDIA too
    ],
)
def test_trellis_sparse_union_int64_window_saturation(
    per_query: bool, seq_q: int, max_blocks: int
) -> None:
    """Extreme int64 window/offset bounds must saturate without signed overflow in union kernels."""
    dev = torch.device("cuda")
    torch.manual_seed(9137 + seq_q + max_blocks)
    int64_max = (1 << 63) - 1
    batch, kv_heads, gqa, head_dim, page_tokens, num_pages = 1, 2, 4, 128, 64, 4
    total_blks = (num_pages * page_tokens) // _SPARSE_BLOCK_TOKENS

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
            .view(1, 1, active_blks)
            .expand(batch, kv_heads, active_blks)
            .contiguous()
        )
        nb = torch.full((batch,), active_blks, dtype=torch.int32, device=dev)

    cases: list[tuple[int | None, torch.Tensor | None, int | None, int | None]] = [
        (1, None, None, int64_max),
        (int64_max, None, int64_max, int64_max),
        (int64_max, None, 10, None),
        (None, torch.tensor([-100], dtype=torch.int32, device=dev), int64_max, int64_max),
    ]
    for q_off_s, q_off_t, wl, wr in cases:
        out, lse = trellis_attention_decode(
            q,
            pool,
            pt,
            block_indices=bi,
            num_blocks=nb,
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
            is_causal=False,
            window_left=wl,
            window_right=wr,
            query_offset=q_off_t if q_off_t is not None else q_off_s,
        )
        if torch.isfinite(rlse).any():
            _assert_sparse_parity(out, lse, ref, rlse)
        else:
            assert torch.equal(out, torch.zeros_like(out))
            assert torch.equal(lse, rlse)


@pytest.mark.gpu
@_REQUIRE_TRELLIS_KV_GPU
@pytest.mark.parametrize(
    ("head_dim", "gqa", "seq_q"),
    [
        (128, 2, 69),  # per-query G_Q=32 (MASK_WORDS=4) + tail group
        (128, 3, 47),  # per-query G_Q=21 (MASK_WORDS=4, non-pow2 GQA) + tail group
        (256, 2, 37),  # D=256 Split-D per-query G_Q=32 (MASK_WORDS=4) + tail group
    ],
)
def test_trellis_sparse_mask32_low_gqa_and_shared_1d_parity(
    head_dim: int,
    gqa: int,
    seq_q: int,
) -> None:
    """Verify MASK_WORDS=4 (G_Q in 17..32) per-query union, overflow, and 1-D shared windowing."""
    dev = torch.device("cuda")
    torch.manual_seed(9200 + head_dim + gqa)
    batch, kv_heads, num_pages, page_tokens, max_blocks = 2, 2, 32, 64, 12
    total_blks = num_pages * (page_tokens // _SPARSE_BLOCK_TOKENS)
    q_heads = kv_heads * gqa

    pool = TrellisKVPagePool.empty(
        num_pages, kv_heads, head_dim, page_tokens=page_tokens, key_bpw=4, value_bpw=4, device=dev
    )
    k_raw, v_raw = _make_structured_kv(
        num_pages, kv_heads, page_tokens, head_dim, device=dev, dtype=torch.bfloat16, seed=9201
    )
    freeze_trellis_kv_pages_(
        k_raw, v_raw, pool, torch.arange(num_pages, dtype=torch.int32, device=dev)
    )
    pt = torch.arange(num_pages, dtype=torch.int32, device=dev).expand(batch, -1).contiguous()
    q = _make_peaky_query(k_raw, batch, q_heads, seq_q, seed=9202)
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
        out, lse = trellis_attention_decode(
            q,
            pool,
            pt,
            block_indices=bi,
            num_blocks=nb,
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
            is_causal=True,
            window_left=256,
            query_offset=q_off,
        )
    _assert_sparse_parity(out, lse, ref, rlse)

    # Also exercise D=128 GQA=4 1-D shared sparse with G_Q=32 / BLOCK_M=128 (MASK_WORDS=4).
    if head_dim == 128 and gqa == 2:
        q_1d = _make_peaky_query(k_raw, batch, kv_heads * 4, 133, seed=9203)
        bi_1d = torch.randint(0, total_blks, (batch, kv_heads, 48), dtype=torch.int32, device=dev)
        nb_1d = torch.tensor([48, 37], dtype=torch.int32, device=dev)
        with torch.inference_mode():
            out_1d, lse_1d = trellis_attention_decode(
                q_1d,
                pool,
                pt,
                block_indices=bi_1d,
                num_blocks=nb_1d,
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
                is_causal=True,
                window_left=300,
                query_offset=q_off,
            )
        _assert_sparse_parity(out_1d, lse_1d, ref_1d, rlse_1d)


@pytest.mark.gpu
@_REQUIRE_TRELLIS_KV_GPU
def test_trellis_sparse_union_hash_64k_and_probe_overflow_parity() -> None:
    """Exercise 64 KB (8192-slot) SMEM hash union: normal, u_cap overflow, and probe overflow."""
    dev = torch.device("cuda")
    torch.manual_seed(9301)
    # 576 pages * 64 tok = 36864 tok = 9216 blocks (> 8192 slots to saturate the 64 KB hash table).
    batch, kv_heads, gqa, head_dim, page_tokens, num_pages = 1, 1, 4, 128, 64, 576
    total_blks = num_pages * (page_tokens // _SPARSE_BLOCK_TOKENS)
    seq_q, max_blocks = 48, 1024  # 3 groups of G_Q=16, u_cap=5120 -> 64 KB hash table on NVIDIA.

    pool = TrellisKVPagePool.empty(
        num_pages, kv_heads, head_dim, page_tokens=page_tokens, key_bpw=4, value_bpw=4, device=dev
    )
    k_raw, v_raw = _make_structured_kv(
        num_pages, kv_heads, page_tokens, head_dim, device=dev, dtype=torch.bfloat16, seed=9302
    )
    freeze_trellis_kv_pages_(
        k_raw, v_raw, pool, torch.arange(num_pages, dtype=torch.int32, device=dev)
    )
    pt = torch.arange(num_pages, dtype=torch.int32, device=dev).unsqueeze(0).contiguous()
    q = _make_peaky_query(k_raw, batch, kv_heads * gqa, seq_q, seed=9303)

    bi = torch.empty((batch, seq_q, max_blocks), dtype=torch.int32, device=dev)
    nb = torch.full((batch, seq_q), max_blocks, dtype=torch.int32, device=dev)
    base = torch.arange(max_blocks, dtype=torch.int32, device=dev)
    # Group 0 (q 0..15): high overlap (~1144 unique blocks <= u_cap=5120 -> stays in MODE 1).
    for sq in range(16):
        bi[0, sq] = (base + sq * 8) % total_blks
    # Group 1 (q 16..31): ~6000 unique blocks (fits in 8192 table, overflows u_cap=5120 -> MODE 0).
    for sq in range(16, 32):
        bi[0, sq] = (base + (sq - 16) * 330) % total_blks
    # Group 2 (q 32..47): 9216 unique blocks (> 8192 slots -> HASH_CAP probe overflow -> MODE 0).
    for sq in range(32, 48):
        bi[0, sq] = (base + (sq - 32) * 576) % total_blks

    with torch.inference_mode():
        out, lse = trellis_attention_decode(
            q, pool, pt, block_indices=bi, num_blocks=nb, is_causal=False, return_lse=True
        )
        ref, rlse = trellis_kv_attention_reference(
            q, pool, pt, block_indices=bi, num_blocks=nb, is_causal=False
        )
    _assert_sparse_parity(out, lse, ref, rlse)


@pytest.mark.gpu
@_REQUIRE_TRELLIS_KV_GPU
@pytest.mark.parametrize("head_dim", [128, 256])
def test_trellis_m0_compact_high_split_k_two_stage_reduce_and_compile(head_dim: int) -> None:
    """Verify MODE 0 compact M_out, 2-stage Split-KV reduce, tail+sinks, and dynamic compile."""
    dev = torch.device("cuda")
    torch.manual_seed(9400 + head_dim)
    batch, kv_heads, phys_pages, logical_pages, page_tokens = 1, 2, 16, 256, 64

    pool = TrellisKVPagePool.empty(
        phys_pages, kv_heads, head_dim, page_tokens=page_tokens, key_bpw=4, value_bpw=4, device=dev
    )
    k_raw, v_raw = _make_structured_kv(
        phys_pages,
        kv_heads,
        page_tokens,
        head_dim,
        device=dev,
        dtype=torch.bfloat16,
        seed=9401 + head_dim,
    )
    freeze_trellis_kv_pages_(
        k_raw, v_raw, pool, torch.arange(phys_pages, dtype=torch.int32, device=dev)
    )
    # Map 256 logical pages (16K tokens -> eff_split_k >= 128 on wide GPUs) onto 16 physical pages.
    pt = (torch.arange(logical_pages, dtype=torch.int32, device=dev) % phys_pages).unsqueeze(0)
    np_t = torch.full((batch,), logical_pages, dtype=torch.int32, device=dev)

    tail_cap = 64
    tk = torch.randn((batch, tail_cap, kv_heads, head_dim), dtype=torch.bfloat16, device=dev) * 0.5
    tv = torch.randn((batch, tail_cap, kv_heads, head_dim), dtype=torch.bfloat16, device=dev) * 0.5
    tlen = torch.tensor([48], dtype=torch.int32, device=dev)

    # 1. Dense MODE 0 compact M_out across <=8 (1-barrier D=128 epilogue), 12, and 16 active rows,
    #    both frozen-only and with live tail + sinks (exercising 2-stage reduce + FROZEN_FLAT).
    for gqa, seq_q, with_tail_sinks in (
        (8, 1, False),
        (8, 1, True),
        (12, 1, True),
        (8, 2, False),
    ):
        q_heads = kv_heads * gqa
        q = _make_peaky_query(k_raw, batch, q_heads, seq_q, seed=9410 + gqa * 10 + seq_q)
        sinks = (
            torch.linspace(-1.0, 1.0, q_heads, dtype=torch.float32, device=dev)
            if with_tail_sinks
            else None
        )
        with torch.inference_mode():
            out, lse = trellis_attention_decode(
                q,
                pool,
                pt,
                num_pages=np_t,
                tail_key=tk if with_tail_sinks else None,
                tail_value=tv if with_tail_sinks else None,
                tail_len=tlen if with_tail_sinks else None,
                sinks=sinks,
                is_causal=True,
                return_lse=True,
            )
            ref, rlse = trellis_kv_attention_reference(
                q,
                pool,
                pt,
                num_pages=np_t,
                tail_key=tk if with_tail_sinks else None,
                tail_value=tv if with_tail_sinks else None,
                tail_len=tlen if with_tail_sinks else None,
                sinks=sinks,
                is_causal=True,
            )
        _assert_sparse_parity(out, lse, ref, rlse)

    # 2. Per-query sparse MTP decode (Q=4, GQA=8, tail=48): compact per-query M_out + tail BM=16.
    gqa_mtp, seq_mtp, max_blks = 8, 4, 512
    q_mtp = _make_peaky_query(k_raw, batch, kv_heads * gqa_mtp, seq_mtp, seed=9450 + head_dim)
    total_blks = logical_pages * (page_tokens // _SPARSE_BLOCK_TOKENS)
    bi_mtp = torch.randint(
        0, total_blks, (batch, seq_mtp, kv_heads, max_blks), dtype=torch.int32, device=dev
    )
    nb_mtp = torch.full((batch, seq_mtp), max_blks, dtype=torch.int32, device=dev)
    with torch.inference_mode():
        out_m, lse_m = trellis_attention_decode(
            q_mtp,
            pool,
            pt,
            np_t,
            block_indices=bi_mtp,
            num_blocks=nb_mtp,
            tail_key=tk,
            tail_value=tv,
            tail_len=tlen,
            is_causal=True,
            return_lse=True,
        )
        ref_m, rlse_m = trellis_kv_attention_reference(
            q_mtp,
            pool,
            pt,
            np_t,
            block_indices=bi_mtp,
            num_blocks=nb_mtp,
            tail_key=tk,
            tail_value=tv,
            tail_len=tlen,
            is_causal=True,
        )
    _assert_sparse_parity(out_m, lse_m, ref_m, rlse_m)

    # 3. torch.compile(fullgraph=True, dynamic=True) over 2-stage reduce + tail + sinks.
    #    Use gqa=2 with seq_q=3 (m_real=6 <= 8) and seq_q=5 (m_real=10 > 8) to avoid Dynamo
    #    0/1 or duck-size (kv_heads=2) specialization while hitting both compact epilogue paths.
    q_c1 = _make_peaky_query(k_raw, batch, kv_heads * 2, 3, seed=9460 + head_dim)
    q_c2 = _make_peaky_query(k_raw, batch, kv_heads * 2, 5, seed=9461 + head_dim)
    sinks_c = torch.linspace(-0.5, 0.5, kv_heads * 2, dtype=torch.float32, device=dev)
    counter = CompileCounterWithBackend("inductor")

    def _run(q_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return trellis_attention_decode(
            q_in,
            pool,
            pt,
            num_pages=np_t,
            tail_key=tk,
            tail_value=tv,
            tail_len=tlen,
            sinks=sinks_c,
            is_causal=True,
            return_lse=True,
        )

    compiled_fn = torch.compile(_run, fullgraph=True, dynamic=True, backend=counter)
    with torch.inference_mode():
        for q_in in (q_c1, q_c2):
            out_e, lse_e = _run(q_in)
            out_c, lse_c = compiled_fn(q_in)
            torch.testing.assert_close(out_c, out_e, atol=0.0, rtol=0.0)
            torch.testing.assert_close(lse_c, lse_e, atol=0.0, rtol=0.0)
    assert counter.frame_count == 1
    assert counter.op_count >= 1


@pytest.mark.gpu
@_REQUIRE_TRELLIS_KV_GPU
@pytest.mark.parametrize("head_dim", [128, 256])
def test_trellis_circular_seam_flatness(head_dim: int) -> None:
    """Verify circular tail-biting seam flatness across 2..6 bpw on page_tokens=4."""
    dev = torch.device("cuda")
    kv_heads, page_tokens = 1, 4

    def _signed_hadamard_forward(values: torch.Tensor) -> torch.Tensor:
        offsets = torch.arange(head_dim, device=values.device)
        word_index = offsets // 32
        selected = torch.full_like(word_index, _SIGNED_HADAMARD_MASK_256[0], dtype=torch.int64)
        for idx in range(1, head_dim // 32):
            selected = torch.where(word_index == idx, _SIGNED_HADAMARD_MASK_256[idx], selected)
        signs = (2 * ((selected >> (offsets % 32)) & 1) - 1).to(torch.float32)
        out = values.to(torch.float32) * signs
        step = 1
        while step < head_dim:
            grouped = out.reshape(*out.shape[:-1], -1, 2, step)
            low, high = grouped.unbind(dim=-2)
            out = torch.stack((low + high, low - high), dim=-2).flatten(-3)
            step *= 2
        return out * (1.0 / math.sqrt(head_dim))

    seam_idx = torch.tensor(
        [0, 1, 2, 3, head_dim - 4, head_dim - 3, head_dim - 2, head_dim - 1],
        device=dev,
        dtype=torch.long,
    )
    raw_k, raw_v = _make_structured_kv(
        16, kv_heads, page_tokens, head_dim, device=dev, dtype=torch.bfloat16, seed=9501 + head_dim
    )
    raw_k_rot = _signed_hadamard_forward(raw_k)
    pids_all = torch.arange(16, dtype=torch.int32, device=dev)
    for bpw in (2, 3, 4, 5, 6):
        pool_bpw = TrellisKVPagePool.empty(
            16, kv_heads, head_dim, page_tokens=page_tokens, key_bpw=bpw, value_bpw=bpw, device=dev
        )
        freeze_trellis_kv_pages_(raw_k, raw_v, pool_bpw, pids_all)
        k_dec, _ = _decode_trellis_pool_ref(pool_bpw)
        k_dec_rot = _signed_hadamard_forward(k_dec.transpose(1, 2))
        err_sq = (k_dec_rot - raw_k_rot).square()
        seam_mse = err_sq[..., seam_idx].mean().item()
        interior_mse = err_sq[..., 16 : head_dim - 16].mean().item()
        assert seam_mse <= 1.35 * interior_mse, (
            f"D={head_dim} bpw={bpw} circular seam MSE spike: "
            f"seam={seam_mse:.6f} vs interior={interior_mse:.6f}"
        )


@pytest.mark.gpu
@_REQUIRE_TRELLIS_KV_GPU
@pytest.mark.parametrize("head_dim", [128, 256])
def test_trellis_page_tokens_4_oob_compile_and_graph(head_dim: int) -> None:
    """Verify page_tokens=4 OOB page_id masking, fullgraph dynamic compile, and graph capture."""
    dev = torch.device("cuda")
    kv_heads, q_heads, page_tokens = 1, 4, 4

    # Out-of-range/negative page_ids masking on odd 4-token batch (total_tokens=12, not mult of 8)
    pool = TrellisKVPagePool.empty(
        6, kv_heads, head_dim, page_tokens=page_tokens, key_bpw=4, value_bpw=4, device=dev
    )
    _fill_poison(pool)
    rk3, rv3 = _make_structured_kv(
        3, kv_heads, page_tokens, head_dim, device=dev, dtype=torch.bfloat16, seed=9510 + head_dim
    )
    pids_oob = torch.tensor([-1, 4, 99], dtype=torch.int32, device=dev)
    freeze_trellis_kv_pages_(rk3, rv3, pool, pids_oob)
    for untouched in (0, 1, 2, 3, 5):
        assert torch.isnan(pool.key_scale[untouched]).all()
        assert torch.isnan(pool.value_scale[untouched]).all()
    assert torch.isfinite(pool.key_scale[4]).all()
    assert torch.isfinite(pool.value_scale[4]).all()

    # torch.compile(fullgraph=True, dynamic=True) + CUDA/HIP Graph capture on page_tokens=4
    rk_g, rv_g = _make_structured_kv(
        5, kv_heads, page_tokens, head_dim, device=dev, dtype=torch.bfloat16, seed=9520 + head_dim
    )
    pids_g = torch.tensor([0, 2, 3, 4, 5], dtype=torch.int32, device=dev)
    bi_g = torch.tensor([[5, 2, 0, 4, 3]], dtype=torch.int32, device=dev)
    nb_g = torch.tensor([5], dtype=torch.int32, device=dev)
    q1 = _make_peaky_query(rk_g, 1, q_heads, 3, seed=9530 + head_dim)
    q2 = _make_peaky_query(rk_g, 1, q_heads, 7, seed=9531 + head_dim)

    counter_p4 = CompileCounterWithBackend("eager")

    def _p4_step(
        k_in: torch.Tensor,
        v_in: torch.Tensor,
        pids_in: torch.Tensor,
        q_in: torch.Tensor,
        bi_in: torch.Tensor,
        nb_in: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        freeze_trellis_kv_pages_(k_in, v_in, pool, pids_in)
        return trellis_attention_decode(
            q_in, pool, None, block_indices=bi_in, num_blocks=nb_in, return_lse=True
        )

    compiled_p4 = torch.compile(_p4_step, fullgraph=True, dynamic=True, backend=counter_p4)
    out_c1, lse_c1 = compiled_p4(rk_g, rv_g, pids_g, q1, bi_g, nb_g)
    out_c2, lse_c2 = compiled_p4(rk_g, rv_g, pids_g, q2, bi_g, nb_g)
    assert counter_p4.frame_count == 1
    ref_c2, rlse_c2 = trellis_kv_attention_reference(
        q2, pool, None, block_indices=bi_g, num_blocks=nb_g
    )
    assert _cosine_sim(out_c2, ref_c2) >= 0.9998
    assert (lse_c2 - rlse_c2).abs().max().item() <= 0.05
    assert torch.isfinite(out_c1).all()
    assert torch.isfinite(lse_c1).all()

    # Graph capture & replay with mutated num_blocks (page_table=None direct physical addressing)
    q_graph = _make_peaky_query(rk_g, 1, q_heads, 1, seed=9540 + head_dim)
    _ = trellis_attention_decode(
        q_graph, pool, None, block_indices=bi_g, num_blocks=nb_g, return_lse=True
    )
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_g, lse_g = trellis_attention_decode(
            q_graph, pool, None, block_indices=bi_g, num_blocks=nb_g, return_lse=True
        )
    nb_g.fill_(3)
    graph.replay()
    torch.cuda.synchronize()
    ref_g, rlse_g = trellis_attention_decode(
        q_graph, pool, None, block_indices=bi_g, num_blocks=nb_g, return_lse=True
    )
    assert torch.equal(out_g, ref_g)
    assert torch.equal(lse_g, rlse_g)


def test_trellis_decode_gate_and_prepare_for_meta() -> None:
    """Validate attn_gate and prepare_for meta tracing without GPU."""
    meta = torch.device("meta")
    mpool = TrellisKVPagePool.empty(2, 2, 256, device=meta)
    mq = torch.empty((2, 3, 8, 256), dtype=torch.bfloat16, device=meta)
    mnp = torch.empty((2,), dtype=torch.int32, device=meta)
    mgate_full = torch.empty((2, 3, 8, 256), dtype=torch.bfloat16, device=meta)
    mgate_scalar = torch.empty((2, 3, 8, 1), dtype=torch.float32, device=meta)
    mdense_w = torch.empty((512, 8 * 256), dtype=torch.bfloat16, device=meta)
    mstatic_scale = torch.empty((), dtype=torch.float32, device=meta)
    mint8_w = ConvRotInt8Tensor.from_quantized(
        torch.empty((512, 8 * 256), dtype=torch.int8, device=meta),
        torch.empty((512,), dtype=torch.float32, device=meta),
        group_size=256,
        logical_dtype=torch.bfloat16,
    )
    mint8_static_w = ConvRotInt8Tensor.from_quantized(
        mint8_w.qdata,
        mint8_w.scale,
        group_size=64,
        logical_dtype=torch.bfloat16,
        act_per_tensor_scale=mstatic_scale,
    )

    out_g = trellis_attention_decode(mq, mpool, None, mnp, attn_gate=mgate_full)
    assert out_g.shape == (2, 3, 8, 256)
    assert out_g.dtype is torch.bfloat16

    prep_d, lse_d = trellis_attention_decode(
        mq, mpool, None, mnp, attn_gate=mgate_scalar, prepare_for=mdense_w, return_lse=True
    )
    assert isinstance(prep_d, PreparedActivation)
    assert prep_d.format == "dense"
    assert prep_d.data.shape == (2, 3, 8 * 256)
    assert prep_d.data.dtype is torch.bfloat16
    assert prep_d.scale is None
    assert lse_d.shape == (2, 3, 8)
    assert lse_d.dtype is torch.float32

    prep_q = trellis_attention_decode(
        mq, mpool, None, mnp, attn_gate=mgate_full, prepare_for=mint8_w
    )
    assert isinstance(prep_q, PreparedActivation)
    assert prep_q.format == "convrot_int8"
    assert prep_q.data.shape == (2, 3, 8 * 256)
    assert prep_q.data.dtype is torch.int8
    assert prep_q.scale is not None
    assert prep_q.scale.shape == (2, 3)
    assert prep_q.group_size == 256
    assert prep_q.input_scale_source is None

    prep_s, lse_s = trellis_attention_decode(
        mq, mpool, None, mnp, prepare_for=mint8_static_w, return_lse=True
    )
    assert isinstance(prep_s, PreparedActivation)
    assert prep_s.format == "convrot_int8"
    assert prep_s.group_size == 64
    assert prep_s.input_scale_source is mstatic_scale
    assert lse_s.shape == (2, 3, 8)


def test_trellis_decode_gate_and_prepare_for_validation() -> None:
    """Validate attn_gate and prepare_for error contracts on meta and CPU."""
    meta = torch.device("meta")
    mpool = TrellisKVPagePool.empty(2, 2, 256, device=meta)
    mq = torch.empty((2, 3, 8, 256), dtype=torch.bfloat16, device=meta)
    mnp = torch.empty((2,), dtype=torch.int32, device=meta)

    bad_meta_cases: tuple[tuple[type[Exception], str, dict[str, object]], ...] = (
        (
            ValueError,
            "attn_gate must have shape",
            {"attn_gate": torch.empty((2, 3, 8, 4), dtype=torch.bfloat16, device=meta)},
        ),
        (
            ValueError,
            "attn_gate must use float16, bfloat16, float32",
            {"attn_gate": torch.empty((2, 3, 8, 1), dtype=torch.int32, device=meta)},
        ),
        (TypeError, r"prepare_for must be a torch\.Tensor or None", {"prepare_for": "bad"}),
        (
            ValueError,
            "prepare_for weight must be 2-D",
            {"prepare_for": torch.empty((2, 512, 8 * 256), dtype=torch.bfloat16, device=meta)},
        ),
        (
            ValueError,
            "prepare_for weight in_features",
            {"prepare_for": torch.empty((512, 1024), dtype=torch.bfloat16, device=meta)},
        ),
        (
            ValueError,
            "prepare_for weight dtype",
            {"prepare_for": torch.empty((512, 8 * 256), dtype=torch.float16, device=meta)},
        ),
        (
            ValueError,
            "prepare_for weight must be on",
            {"prepare_for": torch.empty((512, 8 * 256), dtype=torch.bfloat16)},
        ),
        (
            ValueError,
            "negated or conjugated",
            {
                "prepare_for": torch._neg_view(
                    torch.empty((512, 8 * 256), dtype=torch.bfloat16, device=meta)
                )
            },
        ),
    )
    for exc_type, match, kw in bad_meta_cases:
        with pytest.raises(exc_type, match=match):
            trellis_attention_decode(mq, mpool, None, mnp, **kw)  # type: ignore[arg-type]

    cpool = TrellisKVPagePool.empty(2, 2, 128, device=torch.device("cpu"))
    cq = torch.randn((1, 1, 4, 128), dtype=torch.bfloat16)
    cnp = torch.tensor([1], dtype=torch.int32)
    cw = ConvRotInt8Tensor.from_hp(
        torch.randn((256, 4 * 128), dtype=torch.bfloat16), group_size=256
    )
    with pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"):
        trellis_attention_decode(
            cq, cpool, None, cnp, attn_gate=torch.randn_like(cq), prepare_for=cw
        )
    with pytest.raises(RuntimeError, match="does not support autograd"):
        trellis_attention_decode(
            cq, cpool, None, cnp, attn_gate=torch.randn_like(cq).requires_grad_()
        )
    with pytest.raises(RuntimeError, match="does not support autograd"):
        trellis_attention_decode(
            cq,
            cpool,
            None,
            cnp,
            prepare_for=torch.randn((256, 4 * 128), dtype=torch.bfloat16, requires_grad=True),
        )


def _make_frozen_pool(
    num_pages: int,
    kv_heads: int,
    head_dim: int,
    *,
    page_tokens: int = 16,
    device: torch.device,
    seed: int,
) -> tuple[TrellisKVPagePool, torch.Tensor]:
    pool = TrellisKVPagePool.empty(
        num_pages,
        kv_heads,
        head_dim,
        page_tokens=page_tokens,
        key_bpw=4,
        value_bpw=4,
        device=device,
    )
    rk, rv = _make_structured_kv(
        num_pages, kv_heads, page_tokens, head_dim, device=device, dtype=torch.bfloat16, seed=seed
    )
    freeze_trellis_kv_pages_(
        rk, rv, pool, torch.arange(num_pages, dtype=torch.int32, device=device)
    )
    return pool, rk


def _make_sparse_inputs(
    rk: torch.Tensor,
    num_pages: int,
    batch: int,
    seq_q: int,
    q_heads: int,
    head_dim: int,
    *,
    page_tokens: int = 16,
    device: torch.device,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    q = _make_peaky_query(rk, batch, q_heads, seq_q, seed=seed)
    pt = torch.arange(num_pages, dtype=torch.int32, device=device).expand(batch, -1).contiguous()
    bi = torch.randint(
        0, num_pages * (page_tokens // 4), (batch, seq_q, 12), dtype=torch.int32, device=device
    )
    nb = torch.full((batch, seq_q), 12, dtype=torch.int32, device=device)
    gate = torch.randn((batch, seq_q, q_heads, head_dim), dtype=torch.bfloat16, device=device)
    return q, pt, bi, nb, gate


def _assert_convrot_prep_parity(
    prep_fused: PreparedActivation,
    prep_ref: PreparedActivation,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    check_scale_rel: bool = False,
) -> None:
    assert prep_fused.scale is not None
    assert prep_ref.scale is not None
    # Fused path skips intermediate BF16 truncation, so INT8 codes match within <= 1 LSB.
    assert (prep_fused.data.int() - prep_ref.data.int()).abs().max().item() <= 1
    if check_scale_rel:
        max_s_rel = (
            ((prep_fused.scale - prep_ref.scale).abs() / prep_ref.scale.abs().clamp(min=1e-6))
            .max()
            .item()
        )
        assert max_s_rel <= 1e-2
    assert _cosine_sim(linear(prep_fused, weight, bias), linear(prep_ref, weight, bias)) >= 0.9998


def _make_gate_for_mode(
    gate_mode: str,
    shape: tuple[int, int, int, int],
    *,
    device: torch.device,
    seed: int,
) -> torch.Tensor | None:
    batch, seq_q, q_heads, _ = shape
    gen = torch.Generator(device=device).manual_seed(seed)
    if gate_mode == "none":
        return None
    if gate_mode == "scalar":
        return torch.randn(
            (batch, seq_q, q_heads, 1), dtype=torch.float32, device=device, generator=gen
        )
    if gate_mode == "full":
        return torch.randn(shape, dtype=torch.bfloat16, device=device, generator=gen)
    gate = torch.randn((*shape, 2), dtype=torch.bfloat16, device=device, generator=gen)[..., 1]
    assert gate.stride(-1) == 2
    return gate


@pytest.mark.gpu
@_REQUIRE_TRELLIS_KV_GPU
@pytest.mark.parametrize("head_dim", [128, 256])
@pytest.mark.parametrize("group_size", [16, 64, 256])
@pytest.mark.parametrize("gate_mode", ["none", "scalar", "full", "strided_full"])
def test_trellis_decode_fused_gate_and_prepare_for_parity(
    head_dim: int,
    group_size: int,
    gate_mode: str,
) -> None:
    """Verify fused attn_gate + prepare_for parity against unfused decode + prepare_input."""
    dev = torch.device("cuda")
    kv_heads, q_heads = 2, (16 if head_dim == 256 else 12)  # D=128 exercises non-pow2 Hq=12
    in_features, out_features, batch, seq_q, num_pages = q_heads * head_dim, 512, 2, 3, 12

    pool, rk = _make_frozen_pool(num_pages, kv_heads, head_dim, device=dev, seed=9600 + head_dim)
    q = _make_peaky_query(rk, batch, q_heads, seq_q, seed=9610 + group_size)
    pt = torch.arange(num_pages, dtype=torch.int32, device=dev).expand(batch, -1).contiguous()
    npages = torch.tensor([num_pages, num_pages - 2], dtype=torch.int32, device=dev)
    tk = torch.randn((batch, 12, kv_heads, head_dim), dtype=torch.bfloat16, device=dev)
    tail_kw = {
        "tail_key": tk,
        "tail_value": torch.randn_like(tk),
        "tail_len": torch.tensor([7, 11], dtype=torch.int32, device=dev),
        "sinks": torch.randn((q_heads,), dtype=torch.float32, device=dev),
        "attn_gate": _make_gate_for_mode(
            gate_mode,
            (batch, seq_q, q_heads, head_dim),
            device=dev,
            seed=9620 + head_dim + group_size,
        ),
    }

    w_gen = torch.Generator(device=dev).manual_seed(9630 + head_dim + group_size)
    o_w = ConvRotInt8Tensor.from_hp(
        torch.randn((out_features, in_features), dtype=torch.bfloat16, device=dev, generator=w_gen)
        * 0.02,
        group_size=group_size,
    )
    bias = torch.randn((out_features,), dtype=torch.bfloat16, device=dev, generator=w_gen) * 0.01

    with torch.inference_mode():
        out_fp, lse_fp = trellis_attention_decode(q, pool, pt, npages, **tail_kw, return_lse=True)
        ref_fp, ref_lse = trellis_kv_attention_reference(q, pool, pt, npages, **tail_kw)
        assert _cosine_sim(out_fp, ref_fp) >= 0.9998
        assert (lse_fp - ref_lse).abs().max().item() <= 0.05

        prep_fused, lse_fused = trellis_attention_decode(
            q, pool, pt, npages, **tail_kw, prepare_for=o_w, return_lse=True
        )
        assert isinstance(prep_fused, PreparedActivation)
        assert prep_fused.format == "convrot_int8"
        assert prep_fused.data.shape == (batch, seq_q, in_features)
        assert prep_fused.scale is not None
        assert prep_fused.scale.shape == (batch, seq_q)
        torch.testing.assert_close(lse_fused, lse_fp, atol=1e-4, rtol=1e-4)
        _assert_convrot_prep_parity(
            prep_fused,
            prepare_input(out_fp.reshape(batch, seq_q, in_features), o_w),
            o_w,
            bias,
            check_scale_rel=True,
        )


def _make_prepare_for_fixture(
    dev: torch.device,
) -> tuple[
    TrellisKVPagePool,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    ConvRotInt8Tensor,
    torch.Tensor,
    ConvRotInt8Tensor,
]:
    pool, rk = _make_frozen_pool(8, 2, 256, device=dev, seed=9701)
    q, pt, bi, nb, gate = _make_sparse_inputs(rk, 8, 2, 4, 16, 256, device=dev, seed=9702)
    w_hp = torch.randn((512, 16 * 256), dtype=torch.bfloat16, device=dev) * 0.02
    o_w_dyn = ConvRotInt8Tensor.from_hp(w_hp, group_size=256)
    static_scale = torch.tensor(0.05, dtype=torch.float32, device=dev)
    o_w_static = ConvRotInt8Tensor.from_quantized(
        o_w_dyn.qdata,
        o_w_dyn.scale,
        group_size=256,
        logical_dtype=torch.bfloat16,
        act_per_tensor_scale=static_scale,
    )
    return pool, rk, pt, q, bi, nb, gate, w_hp, o_w_dyn, static_scale, o_w_static


@pytest.mark.gpu
@_REQUIRE_TRELLIS_KV_GPU
def test_trellis_decode_prepare_for_weight_and_kv_edge_cases() -> None:
    """Cover static scale, dense weight, empty KV, >4096 fallback, and ConvRotTrellisTensor."""
    dev = torch.device("cuda")
    pool, rk, pt, q, bi, nb, gate, w_hp, o_w_dyn, static_scale, o_w_static = (
        _make_prepare_for_fixture(dev)
    )
    in_features, out_features = 16 * 256, 512

    with torch.inference_mode():
        out_fp = trellis_attention_decode(
            q, pool, pt, block_indices=bi, num_blocks=nb, attn_gate=gate
        )
        # 1. Static act_per_tensor_scale + per-query sparse routes.
        prep_st = trellis_attention_decode(
            q, pool, pt, block_indices=bi, num_blocks=nb, attn_gate=gate, prepare_for=o_w_static
        )
        prep_st_ref = prepare_input(out_fp.reshape(2, 4, in_features), o_w_static)
        assert prep_st.input_scale_source is static_scale
        assert prep_st.scale is not None
        assert prep_st_ref.scale is not None
        torch.testing.assert_close(prep_st.scale, prep_st_ref.scale, atol=0, rtol=0)
        _assert_convrot_prep_parity(prep_st, prep_st_ref, o_w_static)

        # 2. Dense 2-D prepare_for (zero-copy flatten).
        prep_dense = trellis_attention_decode(
            q, pool, pt, block_indices=bi, num_blocks=nb, attn_gate=gate, prepare_for=w_hp
        )
        assert prep_dense.format == "dense"
        torch.testing.assert_close(
            prep_dense.data, out_fp.reshape(2, 4, in_features), atol=0, rtol=0
        )
        torch.testing.assert_close(
            linear(prep_dense, w_hp),
            torch.nn.functional.linear(out_fp.reshape(2, 4, in_features), w_hp),
            atol=0,
            rtol=0,
        )

        # 3. Empty KV pool (has_frozen=False, has_tail=False) with ConvRot dynamic & static scale.
        empty_pool = TrellisKVPagePool.empty(0, 2, 256, device=dev)
        np0 = torch.zeros((2,), dtype=torch.int32, device=dev)
        prep_e_dyn = trellis_attention_decode(q, empty_pool, None, np0, prepare_for=o_w_dyn)
        assert (prep_e_dyn.data == 0).all()
        assert prep_e_dyn.scale is not None
        assert (prep_e_dyn.scale == 0).all()
        prep_e_st = trellis_attention_decode(q, empty_pool, None, np0, prepare_for=o_w_static)
        assert (prep_e_st.data == 0).all()
        assert prep_e_st.scale is not None
        torch.testing.assert_close(prep_e_st.scale, torch.full((2, 4), 0.05, device=dev))

        # 4. Wide Hq * D > 4096 paths:
        #    - D=256 (Hq=24, 6144 > 4096): parallel per-head ConvRot H4 on NVIDIA, fallback on AMD.
        q_wide = _make_peaky_query(rk, 1, 24, 2, seed=9703)
        gate_wide = torch.randn((1, 2, 24, 1), dtype=torch.float32, device=dev)
        w_wide = ConvRotInt8Tensor.from_hp(
            torch.randn((256, 24 * 256), dtype=torch.bfloat16, device=dev) * 0.02, group_size=256
        )
        np1 = torch.tensor([8], dtype=torch.int32, device=dev)
        out_w = trellis_attention_decode(q_wide, pool, pt[:1], np1, attn_gate=gate_wide)
        prep_w = trellis_attention_decode(
            q_wide, pool, pt[:1], np1, attn_gate=gate_wide, prepare_for=w_wide
        )
        prep_w_ref = prepare_input(out_w.reshape(1, 2, 24 * 256), w_wide)
        _assert_convrot_prep_parity(prep_w, prep_w_ref, w_wide)

        #    - D=128, group_size=256: non-power-of-2 Hq=12 (stride-64 static + dynamic) and
        #      wide Hq=48 (6144 > 4096) fallback path.
        pool128, rk128 = _make_frozen_pool(8, 2, 128, page_tokens=16, device=dev, seed=9704)
        for hq128, use_static in ((12, False), (12, True), (48, False)):
            q128 = _make_peaky_query(rk128, 1, hq128, 1, seed=9705 + hq128)
            g128 = torch.randn((1, 1, hq128, 128), dtype=torch.bfloat16, device=dev)
            w128 = ConvRotInt8Tensor.from_hp(
                torch.randn((128, hq128 * 128), dtype=torch.bfloat16, device=dev) * 0.02,
                group_size=256,
                act_per_tensor_scale=(static_scale if use_static else None),
            )
            out128 = trellis_attention_decode(q128, pool128, pt[:1], np1, attn_gate=g128)
            prep128 = trellis_attention_decode(
                q128, pool128, pt[:1], np1, attn_gate=g128, prepare_for=w128
            )
            prep128_ref = prepare_input(out128.reshape(1, 1, hq128 * 128), w128)
            _assert_convrot_prep_parity(prep128, prep128_ref, w128)

        # 5. ConvRotTrellisTensor prepare_for.
        bpr = in_features // 256
        o_w_trellis = ConvRotTrellisTensor.from_quantized(
            torch.randint(0, 256, (out_features * bpr * 128,), dtype=torch.uint8, device=dev),
            torch.randint(8, 120, (out_features, bpr), dtype=torch.uint8, device=dev),
            torch.full((out_features, 1), 0.001, dtype=torch.float32, device=dev),
            torch.arange(out_features + 1, dtype=torch.int32, device=dev) * 128,
            block_size=256,
            group_size=256,
            logical_dtype=torch.bfloat16,
        )
        prep_tr = trellis_attention_decode(
            q, pool, pt, block_indices=bi, num_blocks=nb, attn_gate=gate, prepare_for=o_w_trellis
        )
        _assert_convrot_prep_parity(
            prep_tr, prepare_input(out_fp.reshape(2, 4, in_features), o_w_trellis), o_w_trellis
        )


@pytest.mark.gpu
@_REQUIRE_TRELLIS_KV_GPU
def test_trellis_decode_prepare_for_stage1_and_opcheck() -> None:
    """Cover stage-1 FROZEN_FLAT fused ConvRot reduction and dynamic/static opcheck."""
    dev = torch.device("cuda")
    pool, _rk, pt, q, bi, nb, gate, _w_hp, o_w_dyn, static_scale, _o_w_static = (
        _make_prepare_for_fixture(dev)
    )

    with torch.inference_mode():
        hi_pool, rk_hi = _make_frozen_pool(64, 2, 256, page_tokens=64, device=dev, seed=9705)
        q_hi = _make_peaky_query(rk_hi, 1, 16, 1, seed=9706)
        pt_hi = torch.arange(64, dtype=torch.int32, device=dev).unsqueeze(0)
        np_hi = torch.tensor([64], dtype=torch.int32, device=dev)
        gate_hi = torch.randn((1, 1, 16, 256), dtype=torch.bfloat16, device=dev)
        out_hi, lse_hi = trellis_attention_decode(
            q_hi, hi_pool, pt_hi, np_hi, attn_gate=gate_hi, return_lse=True
        )
        prep_hi, lse_hi_f = trellis_attention_decode(
            q_hi, hi_pool, pt_hi, np_hi, attn_gate=gate_hi, prepare_for=o_w_dyn, return_lse=True
        )
        torch.testing.assert_close(lse_hi_f, lse_hi, atol=1e-4, rtol=1e-4)
        _assert_convrot_prep_parity(
            prep_hi, prepare_input(out_hi.reshape(1, 1, 16 * 256), o_w_dyn), o_w_dyn
        )

        for sc_arg in (None, static_scale):
            res_op = torch.library.opcheck(
                torch.ops.piper_kernels.trellis_attention_decode.default,
                (
                    q,
                    *pool.buffers(),
                    pt,
                    None,
                    bi,
                    nb,
                    None,
                    None,
                    None,
                    None,
                    None,
                    True,
                    0,
                    -1,
                    -1,
                    None,
                    -1,
                    gate,
                    256,
                    sc_arg,
                ),
                test_utils=_OPCHECK_UTILS,
            )
            assert set(res_op.values()) == {"SUCCESS"}


@pytest.mark.gpu
@_REQUIRE_TRELLIS_KV_GPU
def test_trellis_decode_prepare_for_compile_and_graph() -> None:
    """Cover fullgraph dynamic torch.compile and CUDA/HIP graph replay with prepare_for."""
    dev = torch.device("cuda")
    pool, rk, pt, _q, bi, _nb, _gate, _w_hp, o_w_dyn, _static_scale, _o_w_static = (
        _make_prepare_for_fixture(dev)
    )

    with torch.inference_mode():
        counter = CompileCounterWithBackend("eager")

        def _decode_and_proj(
            q_in: torch.Tensor,
            pt_in: torch.Tensor,
            bi_in: torch.Tensor,
            nb_in: torch.Tensor,
            g_in: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            prep, lse_out = trellis_attention_decode(
                q_in,
                pool,
                pt_in,
                block_indices=bi_in,
                num_blocks=nb_in,
                attn_gate=g_in,
                prepare_for=o_w_dyn,
                return_lse=True,
            )
            return linear(prep, o_w_dyn), lse_out

        compiled = torch.compile(_decode_and_proj, fullgraph=True, dynamic=True, backend=counter)
        c1 = _make_sparse_inputs(rk, 8, 3, 5, 16, 256, device=dev, seed=9710)
        c2 = _make_sparse_inputs(rk, 8, 4, 7, 16, 256, device=dev, seed=9711)
        y_c1, l_c1 = compiled(*c1)
        y_c2, l_c2 = compiled(*c2)
        assert counter.frame_count == 1
        assert y_c1.shape == (3, 5, 512)
        assert l_c1.shape == (3, 5, 16)
        assert y_c2.shape == (4, 7, 512)
        assert l_c2.shape == (4, 7, 16)
        y_ref2, l_ref2 = _decode_and_proj(*c2)
        torch.testing.assert_close(y_c2, y_ref2, atol=0, rtol=0)
        torch.testing.assert_close(l_c2, l_ref2, atol=0, rtol=0)

        # CUDA/HIP Graph capture & replay with mutated num_blocks + live tail (exercises PDL).
        q_gr = _make_peaky_query(rk, 1, 16, 1, seed=9720)
        bi_gr, nb_gr = bi[:1, 0].contiguous(), torch.tensor([12], dtype=torch.int32, device=dev)
        g_gr = torch.randn((1, 1, 16, 256), dtype=torch.bfloat16, device=dev)
        tk_gr = torch.randn((1, 16, 2, 256), dtype=torch.bfloat16, device=dev)
        tv_gr = torch.randn((1, 16, 2, 256), dtype=torch.bfloat16, device=dev)
        tl_gr = torch.tensor([8], dtype=torch.int32, device=dev)
        sinks_gr = torch.randn((16,), dtype=torch.float32, device=dev) * 0.5

        np_gr = torch.tensor([pt.shape[1]], dtype=torch.int32, device=dev)

        def _decode_tail_and_proj() -> tuple[torch.Tensor, torch.Tensor]:
            prep_t, lse_t = trellis_attention_decode(
                q_gr,
                pool,
                pt[:1],
                np_gr,
                block_indices=bi_gr,
                num_blocks=nb_gr,
                tail_key=tk_gr,
                tail_value=tv_gr,
                tail_len=tl_gr,
                sinks=sinks_gr,
                attn_gate=g_gr,
                prepare_for=o_w_dyn,
                return_lse=True,
            )
            return linear(prep_t, o_w_dyn), lse_t

        _ = _decode_tail_and_proj()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            y_gr, lse_gr = _decode_tail_and_proj()
        nb_gr.fill_(6)
        tl_gr.fill_(5)
        graph.replay()
        torch.cuda.synchronize()
        y_gr_ref, lse_gr_ref = _decode_tail_and_proj()
        assert torch.equal(y_gr, y_gr_ref)
        assert torch.equal(lse_gr, lse_gr_ref)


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
        trellis_attention_decode(
            q,
            pool,
            pt,
            None,
            block_indices=bi,
            num_blocks=nb,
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
            tail_key=tk,
            tail_value=tv,
            tail_len=tl,
        )

    out, lse = trellis_attention_decode(
        q,
        pool,
        pt,
        np,
        block_indices=bi,
        num_blocks=nb,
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

    out_cap = trellis_attention_decode(q, pool, pt, np, block_indices=bi, num_blocks=nb)
    assert out_cap.device.type == "meta"
    assert out_cap.shape == q.shape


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

    shape = (batch, kv_heads, max_blocks) if per_head else (batch, max_blocks)
    bi = torch.full(shape, -1, dtype=torch.int32, device=dev)
    if per_head:
        bi[0, 0, :n_row], bi[0, 1, :n_row] = row0, row0.flip(0)
        bi[1, 0, :n_row], bi[1, 1, :n_row] = row1, row1.flip(0)
    else:
        bi[0, :n_row], bi[1, :n_row] = row0, row1
    return bi, torch.tensor([n_row, n_row - 1], dtype=torch.int32, device=dev)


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

    k_pool_f, v_pool_f = _decode_trellis_pool_ref(pool)
    k_frz = k_pool_f[:active_pages].permute(1, 0, 2, 3).reshape(kv_heads, frozen_tokens, head_dim)
    v_frz = v_pool_f[:active_pages].permute(1, 0, 2, 3).reshape(kv_heads, frozen_tokens, head_dim)
    k_flat = torch.cat((k_frz, tk[0, :active_tail].transpose(0, 1).to(torch.float32)), dim=1)
    v_flat = torch.cat((v_frz, tv[0, :active_tail].transpose(0, 1).to(torch.float32)), dim=1)
    scale = head_dim**-0.5

    ref_out = torch.zeros((batch, seq_q, q_heads, head_dim), dtype=torch.float32, device=dev)
    ref_lse = torch.full((batch, seq_q, q_heads), -float("inf"), dtype=torch.float32, device=dev)
    pos_flat = torch.arange(total_tokens, device=dev, dtype=torch.int64)
    blk_flat = pos_flat // _SPARSE_BLOCK_TOKENS
    for qi in range(seq_q):
        p_q = q_off + qi
        open_start = ((p_q + 1) // _SPARSE_BLOCK_TOKENS) * _SPARSE_BLOCK_TOKENS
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


@pytest.mark.gpu
@_REQUIRE_TRELLIS_KV_GPU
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
    blks4_per_page = page_tokens // _SPARSE_BLOCK_TOKENS

    pool = TrellisKVPagePool.empty(
        pool_pages, kv_heads, head_dim, page_tokens=page_tokens, key_bpw=4, value_bpw=4, device=dev
    )
    k_raw, v_raw = _make_structured_kv(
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
    q = _make_peaky_query(k_raw[:3], batch, q_heads, seq_q, seed=9802)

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
        fb0=3 * blks4_per_page,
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
        out, lse = trellis_attention_decode(
            q,
            pool,
            pt,
            np,
            block_indices=bi,
            num_blocks=nb,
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
            tail_key=tk,
            tail_value=tv,
            tail_len=tl,
            sinks=sinks,
            attn_gate=gate,
            is_causal=causal,
            window_left=win_left,
            window_right=win_right,
        )
    _assert_sparse_parity(out, lse, ref, rlse)

    if tail_cap == 64 and seq_q == 4 and per_query and not per_head:
        # Also verify sparse + num_pages WITHOUT a live tail still caps frozen pages at num_pages.
        with torch.inference_mode():
            out_notail, lse_notail = trellis_attention_decode(
                q,
                pool,
                pt,
                np,
                block_indices=bi,
                num_blocks=nb,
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
                sinks=sinks,
            )
        _assert_sparse_parity(out_notail, lse_notail, ref_notail, rlse_notail)

        bi_zero = torch.empty((batch, seq_q, 0), dtype=torch.int32, device=dev)
        nb_zero = torch.zeros((batch, seq_q), dtype=torch.int32, device=dev)
        with torch.inference_mode():
            out_z, lse_z = trellis_attention_decode(
                q,
                pool,
                pt,
                np,
                block_indices=bi_zero,
                num_blocks=nb_zero,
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
                tail_key=tk,
                tail_value=tv,
                tail_len=tl,
                sinks=sinks,
                is_causal=True,
            )
        _assert_sparse_parity(out_z, lse_z, ref_z, rlse_z)


@pytest.mark.gpu
@_REQUIRE_TRELLIS_KV_GPU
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
    k_raw, v_raw = _make_structured_kv(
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

    # Populate SparseIndexerKeyCache across frozen + tail tokens (with commit=False MTP draft).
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
        k_group=4,
        rope_dim=rope_dim,
        dtype=torch.bfloat16,
        device=dev,
    )
    committed_len = total_tokens if commit else (total_tokens - seq_q)
    with torch.inference_mode():
        num_blks_c = update_sparse_indexer_keys_(
            k_idx_all[:, :committed_len],
            cache,
            cos=cos[:, :committed_len],
            sin=sin[:, :committed_len],
            commit=True,
        )
        if not commit:
            num_blks_c = update_sparse_indexer_keys_(
                k_idx_all[:, committed_len:],
                cache,
                cos=cos[:, committed_len:],
                sin=sin[:, committed_len:],
                commit=False,
            )

        q_idx = torch.randn((batch, seq_q, idx_heads, idx_dim), device=dev, dtype=torch.bfloat16)
        q_off = total_tokens - seq_q
        block_indices, num_blocks = sparse_indexer_topk(
            q_idx,
            cache.pooled_keys,
            top_k,
            k_group=4,
            is_causal=True,
            query_offset=q_off,
            num_key_blocks=num_blks_c,
            key_scales=cache.key_scales,
        )
        q = _make_peaky_query(k_raw[:active_pages], batch, q_heads, seq_q, seed=9852)
        out_exact, lse_exact = trellis_attention_decode(
            q,
            pool,
            pt,
            np,
            block_indices=block_indices,
            num_blocks=num_blocks,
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
    _assert_sparse_parity(out_exact, lse_exact, ref_out, ref_lse)

    # Confirm top-k mixed frozen blocks, selected tail blocks, and excluded complete tail blocks.
    frozen_blocks = active_pages * (page_tokens // _SPARSE_BLOCK_TOKENS)
    total_tail_blks = active_tail // _SPARSE_BLOCK_TOKENS
    last_sel = block_indices[0, -1, : int(num_blocks[0, -1].item())]
    assert bool((last_sel < frozen_blocks).any().item())
    in_tail = (last_sel >= frozen_blocks) & (last_sel < frozen_blocks + total_tail_blks)
    assert 0 < int(in_tail.sum().item()) < total_tail_blks


@pytest.mark.gpu
@_REQUIRE_TRELLIS_KV_GPU
def test_trellis_sparse_tail_opcheck_compile_and_graph() -> None:
    """Verify opcheck, fullgraph dynamic torch.compile, and graph replay for sparse + live tail."""
    dev = torch.device("cuda:0")
    torch.manual_seed(9880)
    batch, kv_heads, gqa, head_dim, pool_pages = 2, 2, 4, 128, 8
    q_heads = kv_heads * gqa
    pool = TrellisKVPagePool.empty(
        pool_pages, kv_heads, head_dim, page_tokens=64, key_bpw=4, value_bpw=4, device=dev
    )
    k_raw, v_raw = _make_structured_kv(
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
    q4 = _make_peaky_query(k_raw[:3], batch, q_heads, 4, seed=9882)
    bi4 = torch.randint(0, 60, (batch, 4, 16), dtype=torch.int32, device=dev)
    nb4 = torch.full((batch, 4), 14, dtype=torch.int32, device=dev)

    with torch.inference_mode():
        res_op = torch.library.opcheck(
            torch.ops.piper_kernels.trellis_attention_decode.default,
            (
                q4,
                *pool.buffers(),
                pt,
                np,
                bi4,
                nb4,
                tk,
                tv,
                tl,
                None,
                None,
                True,
                0,
                -1,
                -1,
                None,
                -1,
                None,
                0,
                None,
            ),
            test_utils=_OPCHECK_UTILS,
        )
        assert set(res_op.values()) == {"SUCCESS"}

        counter = CompileCounterWithBackend("inductor")

        @torch.compile(backend=counter, fullgraph=True, dynamic=True)
        def _compiled_sparse_tail(
            q_in: torch.Tensor, bi_in: torch.Tensor, nb_in: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return trellis_attention_decode(
                q_in,
                pool,
                pt,
                np,
                block_indices=bi_in,
                num_blocks=nb_in,
                tail_key=tk,
                tail_value=tv,
                tail_len=tl,
                is_causal=True,
                return_lse=True,
            )

        for seq_q_c in (3, 4, 6):
            qc = _make_peaky_query(k_raw[:3], batch, q_heads, seq_q_c, seed=9885 + seq_q_c)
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
                tail_key=tk,
                tail_value=tv,
                tail_len=tl,
                is_causal=True,
            )
            _assert_sparse_parity(out_c, lse_c, ref_c, rlse_c)
        assert counter.frame_count == 1

        # CUDA/HIP Graph capture + multi-step replay mutating num_pages, tail_len, routes.
        np_g = np.clone()
        tl_g = tl.clone()
        bi_g = bi4.clone()
        nb_g = nb4.clone()
        out_g = torch.empty_like(q4)
        lse_g = torch.empty((batch, 4, q_heads), dtype=torch.float32, device=dev)

        for _ in range(2):
            trellis_attention_decode(
                q4,
                pool,
                pt,
                np_g,
                block_indices=bi_g,
                num_blocks=nb_g,
                tail_key=tk,
                tail_value=tv,
                tail_len=tl_g,
                is_causal=True,
                return_lse=True,
            )
        torch.cuda.synchronize(dev)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            o_cap, l_cap = trellis_attention_decode(
                q4,
                pool,
                pt,
                np_g,
                block_indices=bi_g,
                num_blocks=nb_g,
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
                tail_key=tk,
                tail_value=tv,
                tail_len=tl_g,
                is_causal=True,
            )
            _assert_sparse_parity(out_g, lse_g, ref_g, rlse_g)


@pytest.mark.gpu
@_REQUIRE_TRELLIS_KV_GPU
def test_trellis_sparse_tail_fused_launch_and_tail_only_pool() -> None:
    """Verify sparse tail mask fuses into trellis_kv_prep_query_int8_kernel with 0 frozen pages."""
    dev = torch.device("cuda:0")
    torch.manual_seed(9890)
    batch, kv_heads, gqa, head_dim = 2, 2, 4, 128
    q_heads = kv_heads * gqa

    def _record_launches(fn: object) -> tuple[tuple[torch.Tensor, torch.Tensor], list[str]]:
        assert callable(fn)
        launched: list[str] = []

        def _hook(meta: object) -> None:
            get_fn = getattr(meta, "get", None)
            data = get_fn() if callable(get_fn) else None
            if isinstance(data, dict) and "name" in data:
                launched.append(str(data["name"]))

        triton.knobs.runtime.launch_enter_hook.add(_hook)
        try:
            out = fn()
        finally:
            triton.knobs.runtime.launch_enter_hook.remove(_hook)
        return out, launched  # type: ignore[return-value]

    pool = TrellisKVPagePool.empty(
        4, kv_heads, head_dim, page_tokens=64, key_bpw=4, value_bpw=4, device=dev
    )
    k_raw, v_raw = _make_structured_kv(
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
            q = _make_peaky_query(k_raw[:2], batch, q_heads, seq_q, seed=9892 + seq_q)
            bi = (
                torch.randint(0, 40, (batch, 16), dtype=torch.int32, device=dev)
                if seq_q == 1
                else torch.randint(0, 40, (batch, seq_q, 16), dtype=torch.int32, device=dev)
            )
            nb = (
                torch.full((batch,), 12, dtype=torch.int32, device=dev)
                if seq_q == 1
                else torch.full((batch, seq_q), 12, dtype=torch.int32, device=dev)
            )
            _, launches = _record_launches(
                lambda q=q, bi=bi, nb=nb: trellis_attention_decode(
                    q,
                    pool,
                    pt,
                    np,
                    block_indices=bi,
                    num_blocks=nb,
                    tail_key=tk,
                    tail_value=tv,
                    tail_len=tl,
                    is_causal=True,
                    return_lse=True,
                )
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
        (out_cold, lse_cold), cold_launches = _record_launches(
            lambda: trellis_attention_decode(
                q_cold,
                empty_pool,
                num_pages=np_cold,
                block_indices=bi_cold,
                num_blocks=nb_cold,
                tail_key=tk_cold,
                tail_value=tv_cold,
                tail_len=tl,
                is_causal=True,
                return_lse=True,
            )
        )
        assert cold_launches[0] == "trellis_kv_prep_query_int8_kernel"
        ref_cold, rlse_cold = trellis_kv_attention_reference(
            q_cold,
            empty_pool,
            num_pages=np_cold,
            block_indices=bi_cold,
            num_blocks=nb_cold,
            tail_key=tk_cold,
            tail_value=tv_cold,
            tail_len=tl,
            is_causal=True,
        )
        _assert_sparse_parity(out_cold, lse_cold, ref_cold, rlse_cold)


def _record_triton_launches(fn: object) -> tuple[object, list[str]]:
    """Invoke ``fn`` while capturing launched Triton/Gluon kernel names in order."""
    assert callable(fn)
    launched: list[str] = []

    def _hook(meta: object) -> None:
        get_fn = getattr(meta, "get", None)
        data = get_fn() if callable(get_fn) else None
        if isinstance(data, dict) and "name" in data:
            launched.append(str(data["name"]))

    triton.knobs.runtime.launch_enter_hook.add(_hook)
    try:
        out = fn()
    finally:
        triton.knobs.runtime.launch_enter_hook.remove(_hook)
    return out, launched


@pytest.mark.gpu
@_REQUIRE_TRELLIS_KV_GPU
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
    k_raw, v_raw = _make_structured_kv(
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
            (4, 16, True),
            (4, 64, False),
            (1, 128, False),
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
                _, launches = _record_triton_launches(
                    lambda q=q, tk=tk, tv=tv, tl=tl, prep_w=prep_w: trellis_attention_decode(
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
            res, launches = _record_triton_launches(
                lambda prep_w=prep_w, gate=gate: trellis_attention_decode(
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
@_REQUIRE_TRELLIS_KV_GPU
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
    k_raw, v_raw = _make_structured_kv(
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
                [[0, 2, 32, 34, 35], [1, 3, 32, 35, 36]],
                [[0, 1, 16, 18, 19], [0, 2, 16, 18, 20]],
            ],
            dtype=torch.int32,
            device=dev,
        )
        nb_ph = torch.tensor([5, 5], dtype=torch.int32, device=dev)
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
                        return trellis_attention_decode(
                            q_t,
                            pool,
                            pt,
                            np_t,
                            block_indices=bi_ph,
                            num_blocks=nb_ph,
                            tail_key=tk_t,
                            tail_value=tv_t,
                            tail_len=tl_t,
                            sinks=sinks,
                            is_causal=c_flag,
                            window_left=wl,
                            window_right=wr,
                            return_lse=True,
                        )

                    (out_s, lse_s), launches_s = _record_triton_launches(_call_nc)  # type: ignore[misc]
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
                        tail_key=tk_nc,
                        tail_value=tv_nc,
                        tail_len=tl_cur,
                        sinks=sinks,
                        is_causal=causal,
                        window_left=w_left,
                        window_right=w_right,
                    )
                    _assert_sparse_parity(out_s, lse_s, ref_s, rlse_s)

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
        (prep4, lse4), launches4 = _record_triton_launches(
            lambda: trellis_attention_decode(
                q4,
                pool,
                pt,
                np_t,
                block_indices=bi4,
                num_blocks=nb4,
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
@_REQUIRE_TRELLIS_KV_GPU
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
    k_raw, v_raw = _make_structured_kv(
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
        out_c, lse_c = trellis_attention_decode(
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
@_REQUIRE_TRELLIS_KV_GPU
def test_trellis_unified_convrot_lockfree_edges_and_graph_stress() -> None:  # noqa: PLR0915
    """Verify unified single-kernel ConvRot reduce across edge shapes and 100 graph replays."""
    dev = torch.device("cuda:0")
    torch.manual_seed(9940)

    with torch.inference_mode():
        # 1. Edge cases: Hq=1, Hq=32 D=128 stride-64 (4096 feats), D=128 gs=64, static scale
        #    (zero-atomic fast path for D=256 & static stride-64 for D=128), and tail-only pools.
        for head_dim, kv_heads, q_heads, group_size, use_static, has_frozen, sparse_tail in (
            (256, 2, 16, 256, False, True, False),
            (256, 2, 16, 256, True, True, False),
            (256, 1, 1, 256, False, True, False),
            (256, 1, 1, 256, True, True, False),
            (128, 2, 16, 256, False, True, False),
            (128, 2, 16, 256, True, True, False),
            (128, 2, 16, 64, False, True, False),
            (128, 4, 32, 256, False, True, False),
            (128, 2, 16, 256, False, False, False),
            (256, 2, 16, 256, False, False, True),
        ):
            batch, seq_q = 2, 1
            in_feats = q_heads * head_dim
            num_pages = 4 if has_frozen else 0
            pool = TrellisKVPagePool.empty(
                num_pages, kv_heads, head_dim, page_tokens=64, key_bpw=4, value_bpw=4, device=dev
            )
            if has_frozen:
                k_raw, v_raw = _make_structured_kv(
                    num_pages,
                    kv_heads,
                    64,
                    head_dim,
                    device=dev,
                    dtype=torch.bfloat16,
                    seed=9941 + head_dim + q_heads + group_size,
                )
                freeze_trellis_kv_pages_(
                    k_raw, v_raw, pool, torch.arange(num_pages, dtype=torch.int32, device=dev)
                )
                pt: torch.Tensor | None = (
                    torch.arange(num_pages, dtype=torch.int32, device=dev)
                    .unsqueeze(0)
                    .expand(batch, -1)
                    .contiguous()
                )
                np_t = torch.tensor([3, 2], dtype=torch.int32, device=dev)
            else:
                pt = None
                np_t = torch.zeros((batch,), dtype=torch.int32, device=dev)

            q = torch.randn((batch, seq_q, q_heads, head_dim), dtype=torch.bfloat16, device=dev)
            tk = torch.randn((batch, 16, kv_heads, head_dim), dtype=torch.bfloat16, device=dev)
            tv = torch.randn((batch, 16, kv_heads, head_dim), dtype=torch.bfloat16, device=dev)
            tl_t = torch.tensor([9, 5], dtype=torch.int32, device=dev)
            gate = torch.randn((batch, seq_q, q_heads, head_dim), dtype=torch.bfloat16, device=dev)
            bi = (
                torch.tensor([[0, 2], [1, 3]], dtype=torch.int32, device=dev)
                if sparse_tail
                else None
            )
            nb = torch.tensor([2, 2], dtype=torch.int32, device=dev) if sparse_tail else None

            w_hp = torch.randn((256, in_feats), dtype=torch.bfloat16, device=dev) * 0.05
            o_w_dyn = ConvRotInt8Tensor.from_hp(w_hp, group_size=group_size)
            if use_static:
                static_scale = torch.tensor(0.05, dtype=torch.float32, device=dev)
                o_w = ConvRotInt8Tensor.from_quantized(
                    o_w_dyn.qdata,
                    o_w_dyn.scale,
                    group_size=group_size,
                    logical_dtype=torch.bfloat16,
                    act_per_tensor_scale=static_scale,
                )
            else:
                o_w = o_w_dyn

            (prep, lse_out), launches = _record_triton_launches(  # type: ignore[misc]
                lambda: trellis_attention_decode(
                    q,  # noqa: B023
                    pool,  # noqa: B023
                    pt,  # noqa: B023
                    np_t,  # noqa: B023
                    block_indices=bi,  # noqa: B023
                    num_blocks=nb,  # noqa: B023
                    tail_key=tk,  # noqa: B023
                    tail_value=tv,  # noqa: B023
                    tail_len=tl_t,  # noqa: B023
                    attn_gate=gate,  # noqa: B023
                    is_causal=True,
                    return_lse=True,
                    prepare_for=o_w,  # noqa: B023
                )
            )
            assert isinstance(prep, PreparedActivation)
            assert "trellis_kv_live_tail_attn_kernel" not in launches
            needs_s64 = (group_size == 256) and (head_dim == 128)
            expected_epilogue = ["trellis_kv_split_reduce_unrotate_kernel"]
            if not (rdna4_available() or (use_static and (not needs_s64))):
                expected_epilogue.append(
                    "trellis_kv_quantize_convrot_stride64_kernel"
                    if needs_s64
                    else "trellis_kv_quantize_convrot_groups_kernel"
                )
            assert launches[-len(expected_epilogue) :] == expected_epilogue
            if has_frozen:
                assert len(launches) == 2 + len(expected_epilogue)
                assert launches[0] == "trellis_kv_prep_query_int8_kernel"
            else:
                prefix = ["trellis_kv_prep_query_int8_kernel"] if sparse_tail else []
                assert launches == prefix + expected_epilogue

            ref, rlse = trellis_kv_attention_reference(
                q,
                pool,
                pt,
                np_t,
                block_indices=bi,
                num_blocks=nb,
                tail_key=tk,
                tail_value=tv,
                tail_len=tl_t,
                attn_gate=gate,
                is_causal=True,
            )
            ref_prep = prepare_input(ref.reshape(batch, seq_q, in_feats), o_w)
            torch.testing.assert_close(lse_out, rlse, atol=3e-2, rtol=3e-2)
            torch.testing.assert_close(
                linear(prep, o_w).float(),
                linear(ref_prep, o_w).float(),
                atol=1.5e-1,
                rtol=1.5e-1,
            )

        # 2. Lock-free multi-replay HIP/CUDA Graph stress test (100 replays, D=256 & D=128 s64).
        for head_dim in (256, 128):
            batch, kv_heads, q_heads = 4, 2, 16
            in_feats = q_heads * head_dim
            pool = TrellisKVPagePool.empty(
                8, kv_heads, head_dim, page_tokens=64, key_bpw=4, value_bpw=4, device=dev
            )
            k_raw, v_raw = _make_structured_kv(
                8, kv_heads, 64, head_dim, device=dev, dtype=torch.bfloat16, seed=9960 + head_dim
            )
            freeze_trellis_kv_pages_(
                k_raw, v_raw, pool, torch.arange(8, dtype=torch.int32, device=dev)
            )
            pt_g = (
                torch.arange(8, dtype=torch.int32, device=dev)
                .unsqueeze(0)
                .expand(batch, -1)
                .contiguous()
            )
            np_g = torch.tensor([8, 6, 4, 7], dtype=torch.int32, device=dev)
            q_g = torch.randn((batch, 1, q_heads, head_dim), dtype=torch.bfloat16, device=dev) * 0.4
            tk_g = (
                torch.randn((batch, 16, kv_heads, head_dim), dtype=torch.bfloat16, device=dev) * 0.3
            )
            tv_g = (
                torch.randn((batch, 16, kv_heads, head_dim), dtype=torch.bfloat16, device=dev) * 0.3
            )
            tl_g = torch.tensor([8, 12, 3, 15], dtype=torch.int32, device=dev)
            gate_g = torch.randn((batch, 1, q_heads, head_dim), dtype=torch.bfloat16, device=dev)
            o_w_g = ConvRotInt8Tensor.from_hp(
                torch.randn((256, in_feats), dtype=torch.bfloat16, device=dev) * 0.05,
                group_size=256,
            )
            # Warmup before capture
            p_warm: PreparedActivation | None = None
            for _ in range(2):
                p_warm = trellis_attention_decode(
                    q_g,
                    pool,
                    pt_g,
                    np_g,
                    tail_key=tk_g,
                    tail_value=tv_g,
                    tail_len=tl_g,
                    attn_gate=gate_g,
                    is_causal=True,
                    prepare_for=o_w_g,
                )
            assert isinstance(p_warm, PreparedActivation)
            assert p_warm.scale is not None
            qdata_buf = torch.empty_like(p_warm.data)
            qscale_buf = torch.empty_like(p_warm.scale)
            out_buf = torch.empty_like(linear(p_warm, o_w_g))
            torch.cuda.synchronize(dev)

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                p_cap = trellis_attention_decode(
                    q_g,
                    pool,
                    pt_g,
                    np_g,
                    tail_key=tk_g,
                    tail_value=tv_g,
                    tail_len=tl_g,
                    attn_gate=gate_g,
                    is_causal=True,
                    prepare_for=o_w_g,
                )
                assert isinstance(p_cap, PreparedActivation)
                assert p_cap.scale is not None
                qdata_buf.copy_(p_cap.data)
                qscale_buf.copy_(p_cap.scale)
                out_buf.copy_(linear(p_cap, o_w_g))

            # First replay establishes baseline; 99 rapid replays must match bitwise (no races).
            graph.replay()
            torch.cuda.synchronize(dev)
            base_qdata = qdata_buf.clone()
            base_qscale = qscale_buf.clone()
            for step in range(1, 100):
                graph.replay()
                if step % 10 == 9:
                    torch.cuda.synchronize(dev)
                    assert torch.equal(qdata_buf, base_qdata)
                    assert torch.equal(qscale_buf, base_qscale)

            # Verify mutated input after 100 replays still matches reference.
            tl_g.copy_(torch.tensor([0, 7, 16, 4], dtype=torch.int32, device=dev))
            graph.replay()
            torch.cuda.synchronize(dev)
            ref_s, _ = trellis_kv_attention_reference(
                q_g,
                pool,
                pt_g,
                np_g,
                tail_key=tk_g,
                tail_value=tv_g,
                tail_len=tl_g,
                attn_gate=gate_g,
                is_causal=True,
            )
            ref_s_out = linear(prepare_input(ref_s.reshape(batch, 1, in_feats), o_w_g), o_w_g)
            torch.testing.assert_close(
                out_buf.float(),
                ref_s_out.float().reshape_as(out_buf),
                atol=1.5e-1,
                rtol=1.5e-1,
            )


@pytest.mark.gpu
@_REQUIRE_TRELLIS_KV_GPU
@pytest.mark.parametrize("head_dim", [128, 256])
def test_trellis_convrot_large_batch_parallel_quant_parity(head_dim: int) -> None:
    """Verify large-batch ConvRot (>16 tokens) uses parallel quantizer on both AMD and NVIDIA."""
    dev = torch.device("cuda:0")
    torch.manual_seed(9970 + head_dim)
    batch, seq_q, kv_heads, q_heads = 4, 8, 2, 16
    in_feats = q_heads * head_dim

    with torch.inference_mode():
        pool = TrellisKVPagePool.empty(
            4, kv_heads, head_dim, page_tokens=64, key_bpw=4, value_bpw=4, device=dev
        )
        k_raw, v_raw = _make_structured_kv(
            4, kv_heads, 64, head_dim, device=dev, dtype=torch.bfloat16, seed=9971 + head_dim
        )
        freeze_trellis_kv_pages_(k_raw, v_raw, pool, torch.arange(4, dtype=torch.int32, device=dev))
        pt_lb = (
            torch.arange(4, dtype=torch.int32, device=dev)
            .unsqueeze(0)
            .expand(batch, -1)
            .contiguous()
        )
        np_lb = torch.tensor([4, 3, 2, 4], dtype=torch.int32, device=dev)
        q_lb = (
            torch.randn((batch, seq_q, q_heads, head_dim), dtype=torch.bfloat16, device=dev) * 0.4
        )
        tk_lb = torch.randn((batch, 16, kv_heads, head_dim), dtype=torch.bfloat16, device=dev) * 0.3
        tv_lb = torch.randn((batch, 16, kv_heads, head_dim), dtype=torch.bfloat16, device=dev) * 0.3
        tl_lb = torch.tensor([8, 12, 9, 15], dtype=torch.int32, device=dev)
        o_w_lb = ConvRotInt8Tensor.from_hp(
            torch.randn((256, in_feats), dtype=torch.bfloat16, device=dev) * 0.05,
            group_size=256,
        )
        (prep_lb, lse_lb), launches_lb = _record_triton_launches(  # type: ignore[misc]
            lambda: trellis_attention_decode(
                q_lb,
                pool,
                pt_lb,
                np_lb,
                tail_key=tk_lb,
                tail_value=tv_lb,
                tail_len=tl_lb,
                is_causal=True,
                return_lse=True,
                prepare_for=o_w_lb,
            )
        )
        assert isinstance(prep_lb, PreparedActivation)
        assert "trellis_kv_live_tail_attn_kernel" not in launches_lb
        expected_q_kern = (
            "trellis_kv_quantize_convrot_stride64_kernel"
            if head_dim == 128
            else "trellis_kv_quantize_convrot_groups_kernel"
        )
        assert launches_lb[-2:] == ["trellis_kv_split_reduce_unrotate_kernel", expected_q_kern]
        ref_lb, rlse_lb = trellis_kv_attention_reference(
            q_lb,
            pool,
            pt_lb,
            np_lb,
            tail_key=tk_lb,
            tail_value=tv_lb,
            tail_len=tl_lb,
            is_causal=True,
        )
        ref_lb_prep = prepare_input(ref_lb.reshape(batch, seq_q, in_feats), o_w_lb)
        torch.testing.assert_close(lse_lb, rlse_lb, atol=3e-2, rtol=3e-2)
        torch.testing.assert_close(
            linear(prep_lb, o_w_lb).float(),
            linear(ref_lb_prep, o_w_lb).float(),
            atol=1.5e-1,
            rtol=1.5e-1,
        )


@pytest.mark.gpu
@_REQUIRE_TRELLIS_KV_GPU
@pytest.mark.parametrize("head_dim", [128, 256])
@pytest.mark.parametrize("bpw", [2, 3, 4, 5, 6])
def test_trellis_freeze_small_to_large_n_bit_exact_and_fused_launches(
    head_dim: int, bpw: int
) -> None:
    """Verify small/medium/large-N tiers produce bit-exact results and fuse K+V launches."""
    dev = torch.device("cuda:0")
    kv_heads = 2
    page_tokens = 64
    n_large = 128 if (head_dim == 256 and bpw == 4) else 64
    k_all, v_all = _make_structured_kv(
        n_large, kv_heads, page_tokens, head_dim, device=dev, dtype=torch.bfloat16, seed=7700 + bpw
    )

    with torch.inference_mode():
        # Reference large-batch freeze (exercises high-throughput tier).
        p_large = TrellisKVPagePool.empty(
            n_large,
            kv_heads,
            head_dim,
            page_tokens=page_tokens,
            key_bpw=bpw,
            value_bpw=bpw,
            device=dev,
        )
        _, launches_large = _record_triton_launches(
            lambda: freeze_trellis_kv_pages_(
                k_all, v_all, p_large, torch.arange(n_large, dtype=torch.int32, device=dev)
            )
        )
        assert len(launches_large) == 2
        assert launches_large[0] == "trellis_kv_rht_uncentered_pack_kernel"

        # Small-N (N=1, Tier 1 SMEM-BP on NVIDIA) and medium-N (N=4, Tier 2 L2 1-pair) must be
        # bit-exact with the large-batch result, and guard/OOB page_ids must stay untouched.
        for n_sub in (1, 4):
            p_sub = TrellisKVPagePool.empty(
                n_sub + 2,
                kv_heads,
                head_dim,
                page_tokens=page_tokens,
                key_bpw=bpw,
                value_bpw=bpw,
                device=dev,
            )
            p_sub.key_bitstreams.fill_(0xDEADBEEF)
            p_sub.value_bitstreams.fill_(0xCAFEBABE)
            p_sub.key_scale.fill_(9.5)
            p_sub.value_scale.fill_(-4.5)
            pids_list = [i + 1 for i in range(n_sub)]
            if n_sub == 4:
                pids_list[1] = -1
                pids_list[3] = 999
            pids = torch.tensor(pids_list, dtype=torch.int32, device=dev)
            _, launches_sub = _record_triton_launches(
                lambda _n=n_sub, _p=p_sub, _ids=pids: freeze_trellis_kv_pages_(
                    k_all[:_n], v_all[:_n], _p, _ids
                )
            )
            assert len(launches_sub) == 2
            assert launches_sub[0] == "trellis_kv_rht_uncentered_pack_kernel"
            # Guard slot 0 and skipped slots remain untouched.
            assert torch.all(p_sub.key_bitstreams[0] == 0xDEADBEEF)
            assert torch.all(p_sub.value_bitstreams[0] == 0xCAFEBABE)
            assert torch.all(p_sub.key_scale[0] == 9.5)
            assert torch.all(p_sub.value_scale[0] == -4.5)
            for src_idx, dst_idx in enumerate(pids_list):
                if 0 <= dst_idx < p_sub.num_pages:
                    assert torch.equal(
                        p_sub.key_bitstreams[dst_idx], p_large.key_bitstreams[src_idx]
                    )
                    assert torch.equal(
                        p_sub.value_bitstreams[dst_idx], p_large.value_bitstreams[src_idx]
                    )
                    assert torch.equal(p_sub.key_scale[dst_idx], p_large.key_scale[src_idx])
                    assert torch.equal(p_sub.value_scale[dst_idx], p_large.value_scale[src_idx])


@pytest.mark.gpu
@_REQUIRE_TRELLIS_KV_GPU
@pytest.mark.parametrize("page_tokens", [4, 16, 32, 64])
def test_trellis_freeze_small_n_mixed_bpw_and_page_tokens(page_tokens: int) -> None:
    """Verify small-N freeze under mixed K/V rates and all supported page_tokens."""
    dev = torch.device("cuda:0")
    kv_heads, head_dim = 2, 256
    k_raw, v_raw = _make_structured_kv(
        4,
        kv_heads,
        page_tokens,
        head_dim,
        device=dev,
        dtype=torch.bfloat16,
        seed=8800 + page_tokens,
    )
    pids = torch.tensor([2, -1, 0, 5], dtype=torch.int32, device=dev)

    with torch.inference_mode():
        # Mixed K=4 / V=2 uses unfused single-side launches (4 Triton kernels total) and matches
        # same-rate K=4 and V=2 freezes bit-for-bit on their respective sides.
        p_mixed = TrellisKVPagePool.empty(
            6, kv_heads, head_dim, page_tokens=page_tokens, key_bpw=4, value_bpw=2, device=dev
        )
        p_k4 = TrellisKVPagePool.empty(
            6, kv_heads, head_dim, page_tokens=page_tokens, key_bpw=4, value_bpw=4, device=dev
        )
        p_v2 = TrellisKVPagePool.empty(
            6, kv_heads, head_dim, page_tokens=page_tokens, key_bpw=2, value_bpw=2, device=dev
        )
        for pool in (p_mixed, p_k4, p_v2):
            pool.key_bitstreams.fill_(0xDEADBEEF)
            pool.value_bitstreams.fill_(0xCAFEBABE)
            pool.key_scale.fill_(3.25)
            pool.value_scale.fill_(-2.5)
        _, launches_mixed = _record_triton_launches(
            lambda: freeze_trellis_kv_pages_(k_raw, v_raw, p_mixed, pids)
        )
        assert len(launches_mixed) == 4
        freeze_trellis_kv_pages_(k_raw, v_raw, p_k4, pids)
        freeze_trellis_kv_pages_(k_raw, v_raw, p_v2, pids)
        assert torch.equal(p_mixed.key_bitstreams, p_k4.key_bitstreams)
        assert torch.equal(p_mixed.key_scale, p_k4.key_scale)
        assert torch.equal(p_mixed.value_bitstreams, p_v2.value_bitstreams)
        assert torch.equal(p_mixed.value_scale, p_v2.value_scale)


@pytest.mark.gpu
@_REQUIRE_TRELLIS_KV_GPU
def test_trellis_freeze_small_n_cuda_graph_and_compile() -> None:
    """Verify small-N freeze under CUDA graph capture/replay and dynamic torch.compile."""
    dev = torch.device("cuda:0")
    kv_heads, head_dim, page_tokens = 2, 256, 64
    k_raw, v_raw = _make_structured_kv(
        4, kv_heads, page_tokens, head_dim, device=dev, dtype=torch.bfloat16, seed=8864
    )
    pids = torch.tensor([2, -1, 0, 5], dtype=torch.int32, device=dev)

    with torch.inference_mode():
        p_ref = TrellisKVPagePool.empty(
            6, kv_heads, head_dim, page_tokens=page_tokens, key_bpw=4, value_bpw=4, device=dev
        )
        p_ref.key_bitstreams.fill_(0xDEADBEEF)
        p_ref.value_bitstreams.fill_(0xCAFEBABE)
        p_ref.key_scale.fill_(3.25)
        p_ref.value_scale.fill_(-2.5)
        freeze_trellis_kv_pages_(k_raw, v_raw, p_ref, pids)

        # CUDA graph capture/replay at N=1 (small-N SMEM-BP tier on NVIDIA).
        p_graph = TrellisKVPagePool.empty(
            2, kv_heads, head_dim, page_tokens=page_tokens, key_bpw=4, value_bpw=4, device=dev
        )
        k1, v1 = k_raw[:1].clone(), v_raw[:1].clone()
        pid1 = torch.tensor([1], dtype=torch.int32, device=dev)
        freeze_trellis_kv_pages_(k1, v1, p_graph, pid1)
        torch.cuda.synchronize(dev)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            freeze_trellis_kv_pages_(k1, v1, p_graph, pid1)
        p_graph.key_bitstreams.zero_()
        p_graph.value_bitstreams.zero_()
        g.replay()
        torch.cuda.synchronize(dev)
        assert torch.equal(p_graph.key_bitstreams[1], p_ref.key_bitstreams[2])
        assert torch.equal(p_graph.value_bitstreams[1], p_ref.value_bitstreams[2])
        assert torch.equal(p_graph.key_scale[1], p_ref.key_scale[2])
        assert torch.equal(p_graph.value_scale[1], p_ref.value_scale[2])

        # torch.compile(fullgraph=True, dynamic=True) across changing N (N=3 -> N=4).
        p_comp = TrellisKVPagePool.empty(
            6, kv_heads, head_dim, page_tokens=page_tokens, key_bpw=4, value_bpw=4, device=dev
        )
        p_comp.key_bitstreams.fill_(0xDEADBEEF)
        p_comp.value_bitstreams.fill_(0xCAFEBABE)
        p_comp.key_scale.fill_(3.25)
        p_comp.value_scale.fill_(-2.5)
        counter = CompileCounterWithBackend("eager")

        @torch.compile(backend=counter, fullgraph=True, dynamic=True)
        def _compiled_freeze(k_in: torch.Tensor, v_in: torch.Tensor, ids_in: torch.Tensor):
            freeze_trellis_kv_pages_(k_in, v_in, p_comp, ids_in)
            return p_comp.key_scale

        _compiled_freeze(k_raw[:3].clone(), v_raw[:3].clone(), pids[:3].clone())
        _compiled_freeze(k_raw.clone(), v_raw.clone(), pids.clone())
        assert counter.frame_count == 1
        assert torch.equal(p_comp.key_bitstreams, p_ref.key_bitstreams)
        assert torch.equal(p_comp.value_bitstreams, p_ref.value_bitstreams)
        assert torch.equal(p_comp.key_scale, p_ref.key_scale)
        assert torch.equal(p_comp.value_scale, p_ref.value_scale)

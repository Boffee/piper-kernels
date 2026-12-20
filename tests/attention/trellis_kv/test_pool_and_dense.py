"""Pool storage, validation, meta/FakeTensor, dense freeze, and dense/microblock decode tests."""

from __future__ import annotations

import math

import pytest
import torch
from _triton_inspection import record_triton_launches
from torch._dynamo.testing import CompileCounterWithBackend
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.autograd import forward_ad
from torch.fx.experimental.symbolic_shapes import ShapeEnv

from piper_kernels.attention import (
    TrellisKVPagePool,
    freeze_trellis_kv_pages_,
    merge_attention_lse,
    trellis_attention,
    trellis_kv_storage_specs,
)
from piper_kernels.attention._trellis_kv.reference import (
    decode_trellis_kv_pool,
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


def _sqnr_db(approx: torch.Tensor, ref: torch.Tensor) -> float:
    a = approx.to(torch.float32)
    r = ref.to(torch.float32)
    sig = (r * r).sum().item()
    err = ((a - r) * (a - r)).sum().item()
    if err == 0.0:
        return 100.0
    return 10.0 * math.log10(max(sig, 1e-30) / err)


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


@pytest.mark.parametrize(
    ("head_dim", "page_tokens", "key_bpw", "value_bpw"),
    [
        (128, 4, 2, 2),
        (128, 16, 3, 4),
        (128, 32, 4, 6),
        (128, 64, 5, 2),
        (128, 64, 6, 4),
        (256, 4, 6, 6),
        (256, 16, 5, 2),
        (256, 32, 2, 4),
        (256, 64, 3, 6),
        (256, 64, 4, 4),
    ],
)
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
        trellis_attention(q_d256, pool_d128, None, torch.empty(1, device="meta", dtype=torch.int32))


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
        trellis_attention(q, pool, None, npages)

    # Autograd rejection (reverse and forward AD)
    k_grad = k.clone().requires_grad_(True)
    with pytest.raises(RuntimeError, match="inference-only"):
        freeze_trellis_kv_pages_(k_grad, v, pool, pids)
    q_grad = q.clone().requires_grad_(True)
    with pytest.raises(RuntimeError, match="inference-only"):
        trellis_attention(q_grad, pool, None, npages)
    with forward_ad.dual_level():
        q_dual = forward_ad.make_dual(q, torch.ones_like(q))
        with pytest.raises(RuntimeError, match="inference-only"):
            trellis_attention(q_dual, pool, None, npages)

    # Negated views rejected
    with pytest.raises(ValueError, match="negated or conjugated"):
        trellis_attention(torch._neg_view(q), pool, None, npages)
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
    mpool4 = TrellisKVPagePool.empty(4, 2, 128, page_tokens=4, device="meta")
    mq = torch.empty(2, 1, 6, 128, device="meta", dtype=torch.bfloat16)
    mbi = torch.empty(2, 1, 8, device="meta", dtype=torch.int32)
    mnb = torch.empty(2, 1, device="meta", dtype=torch.int32)
    mnp = torch.empty(2, device="meta", dtype=torch.int32)
    with pytest.raises(ValueError, match="num_pages is required"):
        trellis_attention(mq, mpool, None, None)
    # Optional num_blocks=None is valid when block_indices is provided.
    out_none = trellis_attention(mq, mpool, None, mnp, block_indices=mbi)
    assert out_none.shape == mq.shape
    with pytest.raises(ValueError, match="num_blocks requires block_indices"):
        trellis_attention(mq, mpool, None, mnp, num_blocks=mnb)
    with pytest.raises(ValueError, match="block_indices must have 3 dims"):
        trellis_attention(
            mq,
            mpool,
            block_indices=torch.empty(2, 8, device="meta", dtype=torch.int32),
            num_blocks=mnb,
        )
    with pytest.raises(ValueError, match="num_blocks must have 2 dims"):
        trellis_attention(
            mq,
            mpool,
            block_indices=mbi,
            num_blocks=torch.empty(2, device="meta", dtype=torch.int32),
        )
    with pytest.raises(ValueError, match="3-D block_indices must have shape"):
        trellis_attention(
            mq,
            mpool,
            block_indices=torch.empty(2, 3, 8, device="meta", dtype=torch.int32),
            num_blocks=torch.empty(2, 3, device="meta", dtype=torch.int32),
        )
    with pytest.raises(ValueError, match="4-D block_indices must have shape"):
        trellis_attention(
            mq,
            mpool,
            block_indices=torch.empty(2, 1, 3, 8, device="meta", dtype=torch.int32),
            num_blocks=mnb,
        )
    with pytest.raises(ValueError, match="contiguous"):
        trellis_attention(
            mq,
            mpool,
            block_indices=torch.empty(2, 1, 16, device="meta", dtype=torch.int32)[:, :, ::2],
            num_blocks=mnb,
        )
    with pytest.raises(TypeError, match="block_tokens must be an integer"):
        trellis_attention(mq, mpool, block_indices=mbi, block_tokens=True)
    with pytest.raises(ValueError, match="block_tokens must be >= 1"):
        trellis_attention(mq, mpool, block_indices=mbi, block_tokens=0)
    with pytest.raises(ValueError, match="block_tokens must be <= 32"):
        trellis_attention(mq, mpool, block_indices=mbi, block_tokens=64)
    with pytest.raises(ValueError, match="block_tokens must be one of"):
        trellis_attention(mq, mpool, block_indices=mbi, block_tokens=3)
    with pytest.raises(ValueError, match=r"block_tokens .* must divide page_tokens"):
        trellis_attention(mq, mpool4, block_indices=mbi, block_tokens=8)
    with pytest.raises(ValueError, match="sinks must have shape"):
        trellis_attention(
            mq, mpool, None, mnp, sinks=torch.empty(4, device="meta", dtype=torch.float32)
        )
    with pytest.raises(ValueError, match="sinks must use"):
        trellis_attention(
            mq, mpool, None, mnp, sinks=torch.empty(6, device="meta", dtype=torch.int32)
        )


def test_trellis_meta_and_fake_tensor_tracing() -> None:  # noqa: PLR0915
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
    out_meta, lse_meta = trellis_attention(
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

    # 4-token sparse (4-D shared-query per-head, num_pages=None) + 1-token sparse (num_blocks=None)
    bi_meta = torch.empty(2, 1, 2, 16, device="meta", dtype=torch.int32)
    nb_meta = torch.empty(2, 1, device="meta", dtype=torch.int32)
    out_sp, lse_sp = trellis_attention(
        q_meta,
        pool_meta,
        pt_meta,
        block_indices=bi_meta,
        num_blocks=nb_meta,
        block_tokens=4,
        sinks=sinks_meta,
        return_lse=True,
    )
    assert out_sp.shape == q_meta.shape
    assert lse_sp.shape == (2, 7, 8)

    bi_1tok = torch.empty(2, 7, 16, device="meta", dtype=torch.int32)
    out_sp1, lse_sp1 = trellis_attention(
        q_meta,
        pool_meta,
        pt_meta,
        block_indices=bi_1tok,
        block_tokens=1,
        return_lse=True,
    )
    assert out_sp1.shape == q_meta.shape
    assert lse_sp1.shape == (2, 7, 8)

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
        out_fake, lse_fake = trellis_attention(q_fake, pool_fake, None, np_fake, return_lse=True)
        assert out_fake.shape == (sym_b, sym_sq, 8, 128)
        assert lse_fake.shape == (sym_b, sym_sq, 8)

        bi_fake = torch.empty((sym_b, 1, 16), device="cuda", dtype=torch.int32)
        nb_fake = torch.empty((sym_b, 1), device="cuda", dtype=torch.int32)
        out_sf, lse_sf = trellis_attention(
            q_fake,
            pool_fake,
            block_indices=bi_fake,
            num_blocks=nb_fake,
            block_tokens=4,
            return_lse=True,
        )
        assert out_sf.shape == (sym_b, sym_sq, 8, 128)
        assert lse_sf.shape == (sym_b, sym_sq, 8)

        bi_fake_none = torch.empty((sym_b, sym_sq, 16), device="cuda", dtype=torch.int32)
        out_sfn, lse_sfn = trellis_attention(
            q_fake,
            pool_fake,
            block_indices=bi_fake_none,
            block_tokens=1,
            return_lse=True,
        )
        assert out_sfn.shape == (sym_b, sym_sq, 8, 128)
        assert lse_sfn.shape == (sym_b, sym_sq, 8)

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
        out4_fake, lse4_fake = trellis_attention(
            q_fake,
            pool4_fake,
            block_indices=bi_fake,
            num_blocks=nb_fake,
            block_tokens=4,
            return_lse=True,
        )
        assert out4_fake.shape == (sym_b, sym_sq, 8, 128)
        assert lse4_fake.shape == (sym_b, sym_sq, 8)


# ---------------------------------------------------------------------------
# GPU Hardware Tests (Supported NVIDIA CUDA and AMD ROCm GPUs)
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
@pytest.mark.parametrize(
    ("head_dim", "key_bpw", "value_bpw", "dtype"),
    [
        (128, 2, 2, torch.bfloat16),
        (128, 3, 2, torch.bfloat16),
        (128, 4, 3, torch.bfloat16),
        (128, 4, 4, torch.bfloat16),
        (128, 5, 5, torch.bfloat16),
        (128, 6, 6, torch.bfloat16),
        (128, 4, 4, torch.float16),
        (256, 2, 2, torch.bfloat16),
        (256, 4, 3, torch.float16),
        (256, 6, 6, torch.bfloat16),
    ],
)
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

    raw_k, raw_v = make_structured_kv(
        10, kv_heads, page_tokens, head_dim, device=dev, dtype=dtype, seed=11
    )
    page_ids = torch.tensor([14, 2, 9, 0, 11, 5, 7, 1, 15, 3], dtype=torch.int32, device=dev)
    freeze_trellis_kv_pages_(raw_k, raw_v, pool, page_ids)

    # Check decoded storage quality vs original raw K/V (monotonically improves with bpw)
    k_dec, v_dec = decode_trellis_kv_pool(pool)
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
        q = make_peaky_query(raw_k, 1, q_heads, seq_q, seed=20 + seq_q)
        out, lse = trellis_attention(q, pool, page_table, num_active, return_lse=True)
        ref_out, ref_lse = trellis_kv_attention_reference(q, pool, page_table, num_active)
        assert torch.isfinite(out).all()
        assert torch.isfinite(lse).all()
        assert cosine_sim(out, ref_out) >= 0.9999
        assert _sqnr_db(out, ref_out) >= 42.0
        assert (lse - ref_lse).abs().max().item() <= 0.05


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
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
    rk1, rv1 = make_structured_kv(
        1, 1, page_tokens, head_dim, device=dev, dtype=torch.bfloat16, seed=101
    )
    freeze_trellis_kv_pages_(rk1, rv1, pool1, torch.tensor([2], dtype=torch.int32, device=dev))
    assert torch.isnan(pool1.key_scale[:2]).all()
    assert torch.isnan(pool1.value_scale[:2]).all()
    q1 = make_peaky_query(rk1, 1, 3, 1, seed=102)
    pt1 = torch.tensor([[2]], dtype=torch.int32, device=dev)
    np1 = torch.tensor([1], dtype=torch.int32, device=dev)
    out1, lse1 = trellis_attention(q1, pool1, pt1, np1, return_lse=True)
    ref1, rlse1 = trellis_kv_attention_reference(q1, pool1, pt1, np1)
    assert cosine_sim(out1, ref1) >= 0.9998
    assert (lse1 - rlse1).abs().max().item() <= 0.05

    # Multi-page non-64-aligned active token count (e.g., 5 pages * 4 = 20 tokens)
    kv_heads, q_heads = 2, 6
    pool = TrellisKVPagePool.empty(
        12, kv_heads, head_dim, page_tokens=page_tokens, key_bpw=4, value_bpw=4, device=dev
    )
    _fill_poison(pool)
    rk, rv = make_structured_kv(
        7, kv_heads, page_tokens, head_dim, device=dev, dtype=torch.bfloat16, seed=103
    )
    pids = torch.tensor([10, 4, 8, 1, 6, 3, 9], dtype=torch.int32, device=dev)
    freeze_trellis_kv_pages_(rk, rv, pool, pids)

    pt = torch.tensor([[10, 4, 8, 1, 6], [3, 9, 10, -1, -1]], dtype=torch.int32, device=dev)
    npages = torch.tensor([5, 3], dtype=torch.int32, device=dev)
    for seq_q in (1, 8):
        q = make_peaky_query(rk, 2, q_heads, seq_q, seed=104 + seq_q)
        out, lse = trellis_attention(q, pool, pt, npages, return_lse=True)
        ref, rlse = trellis_kv_attention_reference(q, pool, pt, npages)
        assert cosine_sim(out, ref) >= 0.9999
        assert (lse - rlse).abs().max().item() <= 0.05


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
@pytest.mark.parametrize(
    (
        "head_dim",
        "kv_heads",
        "q_heads",
        "page_tokens",
        "use_page_table",
        "per_head_blocks",
        "seq_q",
    ),
    [
        (256, 2, 24, 64, True, False, 1),  # Qwen 3.8/4 QSA (G=12, D=256)
        (256, 2, 24, 64, False, True, 8),
        (256, 2, 24, 64, True, True, 64),
        (256, 2, 24, 4, False, False, 1),  # 4-token micro-page (D=256)
        (256, 2, 24, 4, True, True, 8),
        (128, 8, 24, 32, True, False, 1),  # Inkling 2 Mini (G=3, D=128)
        (128, 8, 24, 32, False, True, 64),
        (128, 2, 8, 16, True, True, 8),  # Small pages (16 tok = 4 blocks/page)
        (128, 2, 8, 16, False, False, 64),
        (128, 2, 8, 4, False, False, 1),  # 4-token micro-page (D=128)
        (128, 2, 8, 4, True, False, 8),
        (128, 2, 8, 4, False, True, 64),
    ],
)
def test_trellis_4tok_sparse_microblock_decode(
    head_dim: int,
    kv_heads: int,
    q_heads: int,
    page_tokens: int,
    use_page_table: bool,
    per_head_blocks: bool,
    seq_q: int,
) -> None:
    """Verify physical & logical 4-token sparse decode (3-D & 4-D block_indices) + tail + sinks."""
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
    rk, rv = make_structured_kv(
        n_filled, kv_heads, page_tokens, head_dim, device=dev, dtype=torch.bfloat16, seed=201
    )
    phys_perm = torch.tensor(
        [18, 2, 15, 7, 0, 11, 4, 19, 9, 13, 6, 1, 16, 10], dtype=torch.int32, device=dev
    )
    freeze_trellis_kv_pages_(rk, rv, pool, phys_perm)

    blks_per_page = page_tokens // SPARSE_BLOCK_TOKENS
    if use_page_table:
        pt = torch.stack([phys_perm[:10], phys_perm[4:14]], dim=0)  # [2, 10]
        valid_blks_max = 10 * blks_per_page
    else:
        pt = None
        # Valid physical blocks from the first 10 filled pages
        valid_pool_blks = torch.cat(
            [
                torch.arange(
                    int(p) * blks_per_page, (int(p) + 1) * blks_per_page, dtype=torch.int32
                )
                for p in phys_perm[:10].tolist()
            ]
        ).to(dev)

    gen = torch.Generator(device=dev).manual_seed(202)
    max_blocks = 37  # non-multiple-of-16 to exercise partial 64-token sparse tile!
    bi_shape = (batch, 1, kv_heads, max_blocks) if per_head_blocks else (batch, 1, max_blocks)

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
    frozen_blks = int(np_sparse[0].item()) * blks_per_page
    bi[..., 0] = -1
    bi[..., 1] = frozen_blks + 1
    bi[..., 2] = frozen_blks + 4
    bi[..., -1] = 999999
    num_blocks = torch.tensor([[37], [13]], dtype=torch.int32, device=dev)

    q = make_peaky_query(rk, batch, q_heads, seq_q, seed=203)
    tk = torch.randn(
        (batch, 48, kv_heads, head_dim), generator=gen, device=dev, dtype=torch.bfloat16
    )
    tv = torch.randn(
        (batch, 48, kv_heads, head_dim), generator=gen, device=dev, dtype=torch.bfloat16
    )
    tl = torch.tensor([29, 0], dtype=torch.int32, device=dev)
    sinks = torch.randn((q_heads,), generator=gen, device=dev, dtype=torch.float32) * 0.5

    out, lse = trellis_attention(
        q,
        pool,
        pt,
        np_sparse,
        block_indices=bi,
        num_blocks=num_blocks,
        block_tokens=SPARSE_BLOCK_TOKENS,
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
        block_tokens=SPARSE_BLOCK_TOKENS,
        tail_key=tk,
        tail_value=tv,
        tail_len=tl,
        sinks=sinks,
        is_causal=True,
    )
    assert torch.isfinite(out).all()
    assert torch.isfinite(lse).all()
    assert cosine_sim(out, ref_out) >= 0.9998
    assert (lse - ref_lse).abs().max().item() <= 0.06


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
@pytest.mark.parametrize(
    ("sink_dtype", "head_dim"),
    [
        (torch.float32, 128),
        (torch.bfloat16, 128),
        (torch.float16, 128),
        (torch.float32, 256),
        (torch.bfloat16, 256),
    ],
)
def test_trellis_learned_attention_sinks_and_empty_visible(
    sink_dtype: torch.dtype, head_dim: int
) -> None:
    """Verify Inkling-style learned attention sinks across frozen, tail, empty, and -inf cases."""
    dev = torch.device("cuda")
    kv_heads, q_heads = 4, 12  # G=3 (Inkling 2 Mini ratio)
    pool = TrellisKVPagePool.empty(6, kv_heads, head_dim, page_tokens=64, device=dev)
    _fill_poison(pool)
    rk, rv = make_structured_kv(
        4, kv_heads, 64, head_dim, device=dev, dtype=torch.bfloat16, seed=301
    )
    freeze_trellis_kv_pages_(rk, rv, pool, torch.arange(4, dtype=torch.int32, device=dev))

    q = make_peaky_query(rk, 2, q_heads, 4, seed=302)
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

    out, lse = trellis_attention(q, pool, pt, npages, sinks=sinks_mod, return_lse=True)
    ref_out, ref_lse = trellis_kv_attention_reference(q, pool, pt, npages, sinks=sinks_mod)

    assert cosine_sim(out[0], ref_out[0]) >= 0.9998
    assert (lse[0] - ref_lse[0]).abs().max().item() <= 0.06
    # Batch 1 has zero visible keys: output must be 0, finite sink LSE == sink, -inf sink == -inf
    assert (out[1] == 0.0).all()
    assert torch.allclose(
        lse[1, :, :-1], sinks_mod[:-1].to(torch.float32)[None, :].expand(4, q_heads - 1), atol=1e-4
    )
    assert torch.isneginf(lse[1, :, -1]).all()

    # Empty 0-page pool with sinks takes the fast path and must match reference
    empty_pool = TrellisKVPagePool.empty(0, kv_heads, head_dim, device=dev)
    out_e, lse_e = trellis_attention(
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
@REQUIRE_TRELLIS_KV_GPU
@pytest.mark.parametrize(
    ("head_dim", "seq_q", "is_causal"),
    [
        (128, 1, True),
        (128, 2, False),
        (128, 8, True),
        (128, 63, False),
        (128, 64, True),
        (128, 128, False),
        (256, 1, False),
        (256, 8, True),
        (256, 63, True),
        (256, 128, True),
    ],
)
def test_trellis_live_tail_and_lse_merge_equivalence(
    head_dim: int, seq_q: int, is_causal: bool
) -> None:
    dev = torch.device("cuda")
    batch, kv_heads, q_heads, page_tokens = 2, 2, 8, 64
    pool = TrellisKVPagePool.empty(
        16, kv_heads, head_dim, page_tokens=page_tokens, key_bpw=4, value_bpw=4, device=dev
    )
    _fill_poison(pool)
    raw_k, raw_v = make_structured_kv(
        12, kv_heads, page_tokens, head_dim, device=dev, dtype=torch.bfloat16, seed=31
    )
    pids = torch.tensor([15, 12, 9, 6, 3, 0, 14, 11, 8, 5, 2, 1], dtype=torch.int32, device=dev)
    freeze_trellis_kv_pages_(raw_k, raw_v, pool, pids)

    page_table = torch.tensor(
        [[15, 12, 9, 6, 3, 0], [14, 11, 8, -1, -1, -1]], dtype=torch.int32, device=dev
    )
    num_pages = torch.tensor([6, 3], dtype=torch.int32, device=dev)

    # Non-contiguous outer-strided query and tail tensors + non-64-aligned tail lengths
    q_base = make_peaky_query(raw_k, batch, q_heads, seq_q, seed=32)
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

    out, lse = trellis_attention(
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
    assert cosine_sim(out, ref_out) >= 0.9999
    assert (lse - ref_lse).abs().max().item() <= 0.08

    # Verify two-wave merge_attention_lse equivalence (frozen wave + tail-only wave)
    out_f, lse_f = trellis_attention(q, pool, page_table, num_pages, return_lse=True)
    out_t, lse_t = trellis_attention(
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
    assert cosine_sim(out, merged_out) >= 0.99995
    assert (lse - merged_lse).abs().max().item() <= 1e-3


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
@pytest.mark.parametrize(
    ("head_dim", "seq_q", "window_left", "window_right", "is_causal", "tail_n"),
    [
        (128, 1, 256, None, True, 0),
        (128, 8, 300, None, True, 137),
        (128, 64, 420, None, True, 95),
        (128, 8, 200, 90, False, 111),
        (128, 16, None, 120, False, 0),
        (128, 8, 2**62, None, True, 50),
        (128, 64, 0, None, True, 0),
        (256, 8, 300, None, True, 137),
        (256, 64, 0, None, True, 0),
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
    raw_k, raw_v = make_structured_kv(
        12, kv_heads, page_tokens, head_dim, device=dev, dtype=torch.bfloat16, seed=41
    )
    freeze_trellis_kv_pages_(raw_k, raw_v, pool, torch.arange(12, dtype=torch.int32, device=dev))
    page_table = torch.tensor(
        [[0, 1, 2, 3, 4, 5, 6, 7], [11, 10, 9, 8, 7, 6, 0, 0]], dtype=torch.int32, device=dev
    )
    num_pages = torch.tensor([8, 6], dtype=torch.int32, device=dev)
    q = make_peaky_query(raw_k, batch, q_heads, seq_q, seed=42)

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

    out, lse = trellis_attention(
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
    assert cosine_sim(out, ref_out) >= 0.999
    assert (lse - ref_lse).abs().max().item() <= 0.08


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
def test_trellis_invalid_pages_empty_rows_and_strided_arena() -> None:
    dev = torch.device("cuda")
    kv_heads, q_heads, head_dim, page_tokens = 2, 8, 128, 32
    pool, slabs = _make_strided_pool(
        6, kv_heads, head_dim, page_tokens=page_tokens, key_bpw=4, value_bpw=3, device=dev
    )
    sibling_before = {name: slab[:, 1].clone() for name, slab in slabs.items()}

    # Freeze with out-of-range page_ids (-1, 99) mixed with valid pages (4, 0)
    raw_k, raw_v = make_structured_kv(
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
    q = make_peaky_query(raw_k, 3, q_heads, 8, seed=52)
    page_table = torch.tensor(
        [[4, -1, 0, 99], [-1, 55, -2, 10], [0, 4, -1, -1]], dtype=torch.int32, device=dev
    )
    num_pages = torch.tensor([4, 4, 0], dtype=torch.int32, device=dev)
    out, lse = trellis_attention(q, pool, page_table, num_pages, return_lse=True)
    ref_out, ref_lse = trellis_kv_attention_reference(q, pool, page_table, num_pages)

    assert cosine_sim(out[0], ref_out[0]) >= 0.9999
    assert (lse[0] - ref_lse[0]).abs().max().item() <= 0.05
    assert (out[1] == 0.0).all()
    assert (out[2] == 0.0).all()
    assert torch.isneginf(lse[1]).all()
    assert torch.isneginf(lse[2]).all()

    # Zero-page pool and batch=0
    empty_pool = TrellisKVPagePool.empty(0, kv_heads, head_dim, page_tokens=page_tokens, device=dev)
    out_e, lse_e = trellis_attention(
        q[:1], empty_pool, None, torch.zeros((1,), dtype=torch.int32, device=dev), return_lse=True
    )
    assert (out_e == 0.0).all()
    assert torch.isneginf(lse_e).all()

    out_b0, lse_b0 = trellis_attention(
        q[:0], pool, None, torch.empty((0,), dtype=torch.int32, device=dev), return_lse=True
    )
    assert out_b0.shape == (0, 8, q_heads, head_dim)
    assert lse_b0.shape == (0, 8, q_heads)


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
def test_trellis_compile_and_inference_mode() -> None:
    dev = torch.device("cuda")
    kv_heads, q_heads, head_dim, page_tokens = 2, 8, 128, 64

    with torch.inference_mode():
        pool = TrellisKVPagePool.empty(
            8, kv_heads, head_dim, page_tokens=page_tokens, key_bpw=4, value_bpw=4, device=dev
        )
        raw_k, raw_v = make_structured_kv(
            4, kv_heads, page_tokens, head_dim, device=dev, dtype=torch.bfloat16, seed=61
        )
        pids = torch.tensor([0, 2, 5, 7], dtype=torch.int32, device=dev)
        freeze_trellis_kv_pages_(raw_k, raw_v, pool, pids)
        q = make_peaky_query(raw_k, 1, q_heads, 4, seed=62)
        pt = torch.tensor([[0, 2, 5, 7]], dtype=torch.int32, device=dev)
        npages = torch.tensor([4], dtype=torch.int32, device=dev)
        tk = torch.randn((1, 32, kv_heads, head_dim), device=dev, dtype=torch.bfloat16)
        tv = torch.randn_like(tk)
        tl = torch.tensor([19], dtype=torch.int32, device=dev)
        sinks = torch.randn((q_heads,), device=dev, dtype=torch.float32)
        eager_out, eager_lse = trellis_attention(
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
    raw_k2, raw_v2 = make_structured_kv(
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
        return trellis_attention(
            q_in,
            pool_c,
            pt_in,
            np_in,
            block_indices=bi_in,
            num_blocks=nb_in,
            block_tokens=4,
            tail_key=tk_in,
            tail_value=tv_in,
            tail_len=tl_in,
            sinks=sinks_in,
            return_lse=True,
        )

    compiled_step = torch.compile(_step, fullgraph=True, dynamic=True, backend=counter)
    q_c1 = make_peaky_query(raw_k2, 1, q_heads, 5, seed=64)
    q_c2 = make_peaky_query(raw_k2, 1, q_heads, 9, seed=65)
    pt_c = torch.tensor([[0, 2, 5, 7]], dtype=torch.int32, device=dev)
    np_c = torch.tensor([4], dtype=torch.int32, device=dev)
    bi_c = torch.arange(0, 32, 2, dtype=torch.int32, device=dev).view(1, 1, -1)
    nb_c = torch.tensor([[16]], dtype=torch.int32, device=dev)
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
    ref_c2, ref_lse_c2 = trellis_attention(
        q_c2,
        pool_c,
        pt_c,
        np_c,
        block_indices=bi_c,
        num_blocks=nb_c,
        block_tokens=4,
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
@REQUIRE_TRELLIS_KV_GPU
def test_trellis_cuda_graph_and_opcheck() -> None:
    dev = torch.device("cuda")
    kv_heads, q_heads, head_dim, page_tokens = 2, 8, 128, 64
    pool_c = TrellisKVPagePool.empty(
        8, kv_heads, head_dim, page_tokens=page_tokens, key_bpw=4, value_bpw=4, device=dev
    )
    raw_k2, raw_v2 = make_structured_kv(
        4, kv_heads, page_tokens, head_dim, device=dev, dtype=torch.bfloat16, seed=63
    )
    pids_c = torch.tensor([0, 2, 5, 7], dtype=torch.int32, device=dev)
    freeze_trellis_kv_pages_(raw_k2, raw_v2, pool_c, pids_c)

    q_g = make_peaky_query(raw_k2, 1, q_heads, 4, seed=64)
    pt_c = torch.tensor([[0, 2, 5, 7]], dtype=torch.int32, device=dev)
    np_g = torch.tensor([2], dtype=torch.int32, device=dev)
    bi_g = torch.arange(0, 32, dtype=torch.int32, device=dev).view(1, 1, -1)
    nb_g = torch.tensor([[12]], dtype=torch.int32, device=dev)
    tk_c = torch.randn((1, 32, kv_heads, head_dim), device=dev, dtype=torch.bfloat16)
    tv_c = torch.randn_like(tk_c)
    tl_g = torch.tensor([10], dtype=torch.int32, device=dev)
    sinks_g = torch.randn((q_heads,), device=dev, dtype=torch.float32)

    # Dense paged HIP/CUDA Graph capture & replay
    for _ in range(2):
        trellis_attention(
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
        out_g, lse_g = trellis_attention(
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
    q_g.copy_(make_peaky_query(raw_k2, 1, q_heads, 4, seed=66))
    np_g.fill_(4)
    tl_g.fill_(25)
    graph.replay()
    torch.cuda.synchronize()
    ref_g, ref_lse_g = trellis_attention(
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
        trellis_attention(
            q_g,
            pool_c,
            pt_c,
            block_indices=bi_g,
            num_blocks=nb_g,
            block_tokens=4,
            sinks=sinks_g,
            return_lse=True,
        )
    torch.cuda.synchronize()
    graph_sp = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph_sp):
        out_sp, lse_sp = trellis_attention(
            q_g,
            pool_c,
            pt_c,
            block_indices=bi_g,
            num_blocks=nb_g,
            block_tokens=4,
            sinks=sinks_g,
            return_lse=True,
        )
    nb_g.fill_(28)
    graph_sp.replay()
    torch.cuda.synchronize()
    ref_sp, ref_lse_sp = trellis_attention(
        q_g,
        pool_c,
        pt_c,
        block_indices=bi_g,
        num_blocks=nb_g,
        block_tokens=4,
        sinks=sinks_g,
        return_lse=True,
    )
    assert torch.equal(out_sp, ref_sp)
    assert torch.equal(lse_sp, ref_lse_sp)

    # torch.library.opcheck on freeze, dense decode, sparse decode, and num_blocks=None sparse
    res_freeze = torch.library.opcheck(
        torch.ops.piper_kernels.trellis_kv_freeze_pages_.default,
        (raw_k2, raw_v2, *pool_c.buffers(), pids_c),
        test_utils=OPCHECK_UTILS,
    )
    assert set(res_freeze.values()) == {"SUCCESS"}

    res_decode_dense = torch.library.opcheck(
        torch.ops.piper_kernels.trellis_attention.default,
        (
            q_g,
            *pool_c.buffers(),
            pt_c,
            np_g,
            None,
            None,
            1,
            tk_c,
            tv_c,
            tl_g,
            sinks_g,
            None,
            True,
            -1,
            -1,
        ),
        test_utils=OPCHECK_UTILS,
    )
    assert set(res_decode_dense.values()) == {"SUCCESS"}

    res_decode_sparse = torch.library.opcheck(
        torch.ops.piper_kernels.trellis_attention.default,
        (
            q_g,
            *pool_c.buffers(),
            pt_c,
            np_g,
            bi_g,
            nb_g,
            4,
            tk_c,
            tv_c,
            tl_g,
            sinks_g,
            None,
            True,
            -1,
            -1,
        ),
        test_utils=OPCHECK_UTILS,
    )
    assert set(res_decode_sparse.values()) == {"SUCCESS"}

    res_decode_sparse_none = torch.library.opcheck(
        torch.ops.piper_kernels.trellis_attention.default,
        (
            q_g,
            *pool_c.buffers(),
            pt_c,
            np_g,
            bi_g,
            None,
            1,
            tk_c,
            tv_c,
            tl_g,
            sinks_g,
            None,
            True,
            -1,
            -1,
        ),
        test_utils=OPCHECK_UTILS,
    )
    assert set(res_decode_sparse_none.values()) == {"SUCCESS"}


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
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
    out, lse = trellis_attention(q, pool, pt, np_t, sinks=sinks, return_lse=True)
    ref, rlse = trellis_kv_attention_reference(q, pool, pt, np_t, sinks=sinks)
    assert torch.isfinite(out).all()
    assert torch.isfinite(lse).all()
    assert torch.allclose(out.float(), ref.float(), atol=1e-4)
    assert torch.allclose(lse, rlse, atol=1e-4)

    # Sinks autograd and negated-view rejection
    with pytest.raises(RuntimeError, match="inference-only"):
        trellis_attention(q, pool, pt, np_t, sinks=sinks.clone().requires_grad_(True))
    with pytest.raises(ValueError, match="negated or conjugated"):
        trellis_attention(q, pool, pt, np_t, sinks=torch._neg_view(sinks))

    # Strided outer-dim freeze inputs and interleaved q_and_gate[..., 0, :] query view
    k_strided = torch.randn((2, 2, 64, 128), device=dev, dtype=torch.bfloat16).transpose(1, 2)
    v_strided = torch.randn((2, 2, 64, 128), device=dev, dtype=torch.bfloat16).transpose(1, 2)
    freeze_trellis_kv_pages_(
        k_strided, v_strided, pool, torch.tensor([2, 3], dtype=torch.int32, device=dev)
    )
    pt2 = torch.tensor([[2, 3]], dtype=torch.int32, device=dev)
    q_and_gate = torch.randn((1, 4, 8, 2, 128), device=dev, dtype=torch.bfloat16)
    q_interleaved = q_and_gate[..., 0, :]
    out2, lse2 = trellis_attention(q_interleaved, pool, pt2, np_t, return_lse=True)
    ref2, rlse2 = trellis_kv_attention_reference(q_interleaved, pool, pt2, np_t)
    assert cosine_sim(out2, ref2) >= 0.9999
    assert (lse2 - rlse2).abs().max().item() <= 0.05

    # Sparse decode with empty page_table [B, 0] and positive num_blocks (sinks-only & tail-only)
    empty_pt = torch.empty((1, 0), dtype=torch.int32, device=dev)
    bi_pos = torch.tensor([[[0, 1, 2, 3]]], dtype=torch.int32, device=dev)
    nb_pos = torch.tensor([[4]], dtype=torch.int32, device=dev)
    out_ep, lse_ep = trellis_attention(
        q,
        pool,
        empty_pt,
        block_indices=bi_pos,
        num_blocks=nb_pos,
        block_tokens=4,
        sinks=sinks,
        return_lse=True,
    )
    ref_ep, rlse_ep = trellis_kv_attention_reference(
        q,
        pool,
        empty_pt,
        block_indices=bi_pos,
        num_blocks=nb_pos,
        block_tokens=4,
        sinks=sinks,
    )
    assert (out_ep == 0.0).all()
    assert torch.allclose(lse_ep, rlse_ep, atol=1e-4)
    assert torch.equal(out_ep, ref_ep)

    tk = torch.randn((1, 16, 2, 128), device=dev, dtype=torch.bfloat16)
    tv = torch.randn_like(tk)
    tl = torch.tensor([11], dtype=torch.int32, device=dev)
    np_zero = torch.tensor([0], dtype=torch.int32, device=dev)
    out_ept, lse_ept = trellis_attention(
        q,
        pool,
        empty_pt,
        np_zero,
        block_indices=bi_pos,
        num_blocks=nb_pos,
        block_tokens=4,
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
        block_tokens=4,
        tail_key=tk,
        tail_value=tv,
        tail_len=tl,
        sinks=sinks,
    )
    assert cosine_sim(out_ept, ref_ept) >= 0.9999
    assert (lse_ept - rlse_ept).abs().max().item() <= 1e-3


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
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
    out_hi, lse_hi = trellis_attention(q_hi, pool_hi, pt_hi, np_hi, return_lse=True)
    ref_hi, rlse_hi = trellis_kv_attention_reference(q_hi, pool_hi, pt_hi, np_hi)
    assert torch.isfinite(out_hi).all()
    assert torch.isfinite(lse_hi).all()
    assert cosine_sim(out_hi, ref_hi) >= 0.999
    assert (lse_hi - rlse_hi).abs().max().item() <= 0.05


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
def test_trellis_multi_gpu_non_current_device_preserves_device_state() -> None:
    if torch.cuda.device_count() < 2:
        pytest.skip("Multi-GPU non-current device check requires >= 2 GPUs")
    torch.cuda.set_device(0)
    dev1 = torch.device("cuda:1")
    pool = TrellisKVPagePool.empty(8, 2, 128, page_tokens=64, key_bpw=4, value_bpw=4, device=dev1)
    k, v = make_structured_kv(4, 2, 64, 128, device=dev1, dtype=torch.bfloat16, seed=71)
    pids = torch.tensor([0, 2, 5, 7], dtype=torch.int32, device=dev1)
    freeze_trellis_kv_pages_(k, v, pool, pids)
    assert torch.cuda.current_device() == 0

    q = make_peaky_query(k, 1, 8, 4, seed=72)
    pt = torch.tensor([[0, 2, 5, 7]], dtype=torch.int32, device=dev1)
    np_t = torch.tensor([4], dtype=torch.int32, device=dev1)
    tk = torch.randn((1, 32, 2, 128), device=dev1, dtype=torch.bfloat16)
    tv = torch.randn_like(tk)
    tl = torch.tensor([17], dtype=torch.int32, device=dev1)
    sinks = torch.randn((8,), device=dev1, dtype=torch.float32)

    out, lse = trellis_attention(
        q, pool, pt, np_t, tail_key=tk, tail_value=tv, tail_len=tl, sinks=sinks, return_lse=True
    )
    assert torch.cuda.current_device() == 0
    ref, rlse = trellis_kv_attention_reference(
        q, pool, pt, np_t, tail_key=tk, tail_value=tv, tail_len=tl, sinks=sinks
    )
    assert cosine_sim(out, ref) >= 0.9999
    assert (lse - rlse).abs().max().item() <= 0.05

    # Failed validation on non-current device must restore current_device == 0
    with pytest.raises(ValueError, match="must have shape"):
        freeze_trellis_kv_pages_(k[:, :1], v, pool, pids)
    assert torch.cuda.current_device() == 0


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
def test_trellis_invalid_ids_ignore_poisoned_page_zero() -> None:
    """Invalid page/block IDs must not propagate NaNs from uninitialized page 0."""
    dev = torch.device("cuda")
    pool = TrellisKVPagePool.empty(2, 2, 128, page_tokens=16, key_bpw=4, value_bpw=4, device=dev)
    pool.key_scale[0].fill_(float("nan"))
    pool.value_scale[0].fill_(float("nan"))

    k, v = make_structured_kv(1, 2, 16, 128, device=dev, dtype=torch.bfloat16, seed=81)
    freeze_trellis_kv_pages_(k, v, pool, torch.tensor([1], dtype=torch.int32, device=dev))

    q = make_peaky_query(k, 1, 8, 2, seed=82)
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
        out, lse = trellis_attention(
            q,
            pool,
            page_table,
            num_pages,
            block_indices=block_indices,
            num_blocks=num_blocks,
            block_tokens=4,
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
            block_tokens=4,
            **tail_kw,
        )
        for tensor in (out, lse, ref, rlse):
            assert torch.isfinite(tensor).all()
        assert cosine_sim(out, ref) >= 0.9999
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
        block_indices=torch.tensor([[[-1, 4, 5, 99]]], dtype=torch.int32, device=dev),
        num_blocks=torch.tensor([[4]], dtype=torch.int32, device=dev),
    )
    _assert_matches(
        torch.tensor([[-1, 1]], dtype=torch.int32, device=dev),
        torch.tensor([2], dtype=torch.int32, device=dev),
        block_indices=torch.tensor([[[0, 4, 5, -1, 99]]], dtype=torch.int32, device=dev),
        num_blocks=torch.tensor([[5]], dtype=torch.int32, device=dev),
        with_tail=True,
    )


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
@pytest.mark.parametrize("head_dim", [128, 256])
def test_trellis_m0_compact_high_split_k_two_stage_reduce_and_compile(head_dim: int) -> None:
    """Verify MODE 0 compact M_out, 2-stage Split-KV reduce, tail+sinks, and dynamic compile."""
    dev = torch.device("cuda")
    torch.manual_seed(9400 + head_dim)
    batch, kv_heads, phys_pages, logical_pages, page_tokens = 1, 2, 16, 256, 64

    pool = TrellisKVPagePool.empty(
        phys_pages, kv_heads, head_dim, page_tokens=page_tokens, key_bpw=4, value_bpw=4, device=dev
    )
    k_raw, v_raw = make_structured_kv(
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
        q = make_peaky_query(k_raw, batch, q_heads, seq_q, seed=9410 + gqa * 10 + seq_q)
        sinks = (
            torch.linspace(-1.0, 1.0, q_heads, dtype=torch.float32, device=dev)
            if with_tail_sinks
            else None
        )
        with torch.inference_mode():
            out, lse = trellis_attention(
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
        assert_sparse_parity(out, lse, ref, rlse)

    # 2. Per-query sparse MTP decode (Q=4, GQA=8, tail=48): compact per-query M_out + tail BM=16.
    gqa_mtp, seq_mtp, max_blks = 8, 4, 512
    q_mtp = make_peaky_query(k_raw, batch, kv_heads * gqa_mtp, seq_mtp, seed=9450 + head_dim)
    total_blks = logical_pages * (page_tokens // SPARSE_BLOCK_TOKENS)
    bi_mtp = torch.randint(
        0, total_blks, (batch, seq_mtp, kv_heads, max_blks), dtype=torch.int32, device=dev
    )
    nb_mtp = torch.full((batch, seq_mtp), max_blks, dtype=torch.int32, device=dev)
    with torch.inference_mode():
        out_m, lse_m = trellis_attention(
            q_mtp,
            pool,
            pt,
            np_t,
            block_indices=bi_mtp,
            num_blocks=nb_mtp,
            block_tokens=SPARSE_BLOCK_TOKENS,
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
            block_tokens=SPARSE_BLOCK_TOKENS,
            tail_key=tk,
            tail_value=tv,
            tail_len=tlen,
            is_causal=True,
        )
    assert_sparse_parity(out_m, lse_m, ref_m, rlse_m)

    # 3. torch.compile(fullgraph=True, dynamic=True) over 2-stage reduce + tail + sinks.
    #    Use gqa=2 with seq_q=3 (m_real=6 <= 8) and seq_q=5 (m_real=10 > 8) to avoid Dynamo
    #    0/1 or duck-size (kv_heads=2) specialization while hitting both compact epilogue paths.
    q_c1 = make_peaky_query(k_raw, batch, kv_heads * 2, 3, seed=9460 + head_dim)
    q_c2 = make_peaky_query(k_raw, batch, kv_heads * 2, 5, seed=9461 + head_dim)
    sinks_c = torch.linspace(-0.5, 0.5, kv_heads * 2, dtype=torch.float32, device=dev)
    counter = CompileCounterWithBackend("inductor")

    def _run(q_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return trellis_attention(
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
@REQUIRE_TRELLIS_KV_GPU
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
    raw_k, raw_v = make_structured_kv(
        16, kv_heads, page_tokens, head_dim, device=dev, dtype=torch.bfloat16, seed=9501 + head_dim
    )
    raw_k_rot = _signed_hadamard_forward(raw_k)
    pids_all = torch.arange(16, dtype=torch.int32, device=dev)
    for bpw in (2, 3, 4, 5, 6):
        pool_bpw = TrellisKVPagePool.empty(
            16, kv_heads, head_dim, page_tokens=page_tokens, key_bpw=bpw, value_bpw=bpw, device=dev
        )
        freeze_trellis_kv_pages_(raw_k, raw_v, pool_bpw, pids_all)
        k_dec, _ = decode_trellis_kv_pool(pool_bpw)
        k_dec_rot = _signed_hadamard_forward(k_dec.transpose(1, 2))
        err_sq = (k_dec_rot - raw_k_rot).square()
        seam_mse = err_sq[..., seam_idx].mean().item()
        interior_mse = err_sq[..., 16 : head_dim - 16].mean().item()
        assert seam_mse <= 1.35 * interior_mse, (
            f"D={head_dim} bpw={bpw} circular seam MSE spike: "
            f"seam={seam_mse:.6f} vs interior={interior_mse:.6f}"
        )


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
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
    rk3, rv3 = make_structured_kv(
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
    rk_g, rv_g = make_structured_kv(
        5, kv_heads, page_tokens, head_dim, device=dev, dtype=torch.bfloat16, seed=9520 + head_dim
    )
    pids_g = torch.tensor([0, 2, 3, 4, 5], dtype=torch.int32, device=dev)
    bi_g = torch.tensor([[[5, 2, 0, 4, 3]]], dtype=torch.int32, device=dev)
    nb_g = torch.tensor([[5]], dtype=torch.int32, device=dev)
    q1 = make_peaky_query(rk_g, 1, q_heads, 3, seed=9530 + head_dim)
    q2 = make_peaky_query(rk_g, 1, q_heads, 7, seed=9531 + head_dim)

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
        return trellis_attention(
            q_in,
            pool,
            None,
            block_indices=bi_in,
            num_blocks=nb_in,
            block_tokens=4,
            return_lse=True,
        )

    compiled_p4 = torch.compile(_p4_step, fullgraph=True, dynamic=True, backend=counter_p4)
    out_c1, lse_c1 = compiled_p4(rk_g, rv_g, pids_g, q1, bi_g, nb_g)
    out_c2, lse_c2 = compiled_p4(rk_g, rv_g, pids_g, q2, bi_g, nb_g)
    assert counter_p4.frame_count == 1
    ref_c2, rlse_c2 = trellis_kv_attention_reference(
        q2, pool, None, block_indices=bi_g, num_blocks=nb_g, block_tokens=4
    )
    assert cosine_sim(out_c2, ref_c2) >= 0.9998
    assert (lse_c2 - rlse_c2).abs().max().item() <= 0.05
    assert torch.isfinite(out_c1).all()
    assert torch.isfinite(lse_c1).all()

    # Graph capture & replay with mutated num_blocks (page_table=None direct physical addressing)
    q_graph = make_peaky_query(rk_g, 1, q_heads, 1, seed=9540 + head_dim)
    _ = trellis_attention(
        q_graph,
        pool,
        None,
        block_indices=bi_g,
        num_blocks=nb_g,
        block_tokens=4,
        return_lse=True,
    )
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_g, lse_g = trellis_attention(
            q_graph,
            pool,
            None,
            block_indices=bi_g,
            num_blocks=nb_g,
            block_tokens=4,
            return_lse=True,
        )
    nb_g.fill_(3)
    graph.replay()
    torch.cuda.synchronize()
    ref_g, rlse_g = trellis_attention(
        q_graph,
        pool,
        None,
        block_indices=bi_g,
        num_blocks=nb_g,
        block_tokens=4,
        return_lse=True,
    )
    assert torch.equal(out_g, ref_g)
    assert torch.equal(lse_g, rlse_g)


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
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
    k_all, v_all = make_structured_kv(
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
        _, launches_large = record_triton_launches(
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
            _, launches_sub = record_triton_launches(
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
@REQUIRE_TRELLIS_KV_GPU
@pytest.mark.parametrize("page_tokens", [4, 16, 32, 64])
def test_trellis_freeze_small_n_mixed_bpw_and_page_tokens(page_tokens: int) -> None:
    """Verify small-N freeze under mixed K/V rates and all supported page_tokens."""
    dev = torch.device("cuda:0")
    kv_heads, head_dim = 2, 256
    k_raw, v_raw = make_structured_kv(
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
        _, launches_mixed = record_triton_launches(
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
@REQUIRE_TRELLIS_KV_GPU
def test_trellis_freeze_small_n_cuda_graph_and_compile() -> None:
    """Verify small-N freeze under CUDA graph capture/replay and dynamic torch.compile."""
    dev = torch.device("cuda:0")
    kv_heads, head_dim, page_tokens = 2, 256, 64
    k_raw, v_raw = make_structured_kv(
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

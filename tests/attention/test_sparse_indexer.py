"""Public-contract tests for block-pooled sparse indexer scoring, top-k, and key compression."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Literal

import pytest
import torch
import triton
import triton.language as tl
from _accelerators import sm12x_available
from _triton_inspection import capture_triton_launches
from torch._dynamo.testing import CompileCounterWithBackend
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.autograd import forward_ad
from torch.fx.experimental.symbolic_shapes import ShapeEnv

from piper_kernels._triton.targets import AcceleratorTarget, device_multiprocessor_count
from piper_kernels.attention import (
    SparseIndexerKeyCache,
    sparse_indexer_storage_specs,
    sparse_indexer_topk,
    update_sparse_indexer_keys_,
)
from piper_kernels.attention._sparse_indexer.contracts import SparseIndexerScoreInputs
from piper_kernels.attention._sparse_indexer.dispatch import select_score_plan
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

_BF16, _FP16, _FP32, _I8 = torch.bfloat16, torch.float16, torch.float32, torch.int8


# ---------------------------------------------------------------------------
# Reference-backed parity, cache, AoS slab, and CUDA Graph helpers
# ---------------------------------------------------------------------------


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
            row_got, row_ref = got_ids[b, q].tolist(), ref_ids[b, q].tolist()
            assert row_got[cnt:] == [-1] * (top_k - cnt)
            valid_got = row_got[:cnt]
            assert valid_got == sorted(set(valid_got)), "selected IDs must be strictly ascending"
            if valid_got == row_ref[:cnt]:
                continue
            only_got = set(valid_got) - set(row_ref[:cnt])
            only_ref = set(row_ref[:cnt]) - set(valid_got)
            assert len(only_got) == len(only_ref)
            min_got = min(float(scores[b, q, idx].item()) for idx in only_got)
            max_ref = max(float(scores[b, q, idx].item()) for idx in only_ref)
            assert abs(min_got - max_ref) <= tol, (
                f"mismatch at (b={b}, q={q}): min_got={min_got}, max_ref={max_ref}"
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


def _assert_cache_close(
    got: SparseIndexerKeyCache,
    ref: SparseIndexerKeyCache,
    blocks: int | torch.Tensor,
    *,
    start: int = 0,
    raw_dtype: torch.dtype = _BF16,
    int8_mode: Literal["diff1", "exact", "dequant"] = "diff1",
    scale_atol: float = 1e-4,
    scale_rtol: float = 1e-4,
    float_tol: float | None = None,
    check_tail: bool = False,
) -> None:
    """Unified parity check for float/INT8 ``SparseIndexerKeyCache`` keys, scales, and tail."""
    tol = float_tol if float_tol is not None else (1e-5 if raw_dtype is _FP32 else 2e-2)
    per_batch = (
        [(b, int(blocks[b].item())) for b in range(int(blocks.shape[0]))]
        if isinstance(blocks, torch.Tensor)
        else [(b, blocks) for b in range(got.batch_size)]
    )
    for b, end in per_batch:
        g_pk, r_pk = got.pooled_keys[b, start:end], ref.pooled_keys[b, start:end]
        if got.dtype is _I8:
            assert got.key_scales is not None
            assert ref.key_scales is not None
            g_sc, r_sc = got.key_scales[b, start:end], ref.key_scales[b, start:end]
            if int8_mode == "dequant":
                torch.testing.assert_close(
                    g_pk.float() * g_sc.unsqueeze(-1),
                    r_pk.float() * r_sc.unsqueeze(-1),
                    atol=4e-2,
                    rtol=2e-2,
                )
            else:
                torch.testing.assert_close(g_sc, r_sc, atol=scale_atol, rtol=scale_rtol)
                if int8_mode == "exact":
                    assert torch.equal(g_pk, r_pk)
                elif g_pk.numel() > 0:
                    assert (
                        int((g_pk.to(torch.int32) - r_pk.to(torch.int32)).abs().max().item()) <= 1
                    )
        else:
            torch.testing.assert_close(g_pk, r_pk, atol=tol, rtol=tol)

    if check_tail and got.tail_keys is not None and ref.tail_keys is not None:
        assert torch.equal(got.tail_keys, ref.tail_keys)
        if got.tail_cos is not None and ref.tail_cos is not None:
            assert got.tail_sin is not None
            assert ref.tail_sin is not None
            assert torch.equal(got.tail_cos, ref.tail_cos)
            assert torch.equal(got.tail_sin, ref.tail_sin)


def _alloc_cache(
    batch: int,
    max_blocks: int,
    d_idx: int,
    *,
    block_tokens: int = 4,
    ring: int | None = None,
    rope_dim: int | None = None,
    dtype: torch.dtype = _BF16,
    tail_dtype: torch.dtype = _BF16,
    device: torch.device | str = "cuda:0",
    guard_val: int | float | None = None,
) -> SparseIndexerKeyCache:
    cache = SparseIndexerKeyCache.empty(
        batch,
        max_blocks,
        d_idx,
        block_tokens=block_tokens,
        tail_ring_size=(16 if ring is None else ring) if block_tokens > 1 else None,
        rope_dim=rope_dim,
        dtype=dtype,
        tail_dtype=tail_dtype if dtype is _I8 else None,
        device=device,
    )
    if guard_val is not None:
        cache.pooled_keys.fill_(guard_val)
        if cache.key_scales is not None:
            cache.key_scales.fill_(7.25)
    return cache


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
        batch_size = shape[0] if batch_size is None else batch_size
        assert shape[0] == batch_size
        inner = shape[1:]
        nbytes = math.prod(inner) * dtype.itemsize
        offsets.append((name, inner, dtype, nbytes, cursor))
        cursor = (cursor + nbytes + align - 1) & ~(align - 1)
    assert batch_size is not None
    slab = torch.empty((batch_size, max(align, cursor)), dtype=torch.uint8, device=device)
    views = {
        name: slab[:, off : off + nbytes].view(dtype).view(batch_size, *inner)
        for name, inner, dtype, nbytes, off in offsets
    }
    return slab, views


def _make_aos_pair(
    cache_dtype: torch.dtype, dev: torch.device, gen: torch.Generator
) -> tuple[torch.Tensor, SparseIndexerKeyCache, SparseIndexerKeyCache, Norm]:
    specs = sparse_indexer_storage_specs(
        4,
        32,
        128,
        block_tokens=4,
        tail_ring_size=16,
        rope_dim=64,
        dtype=cache_dtype,
        tail_dtype=_BF16,
    )
    slab, views = _pack_aos_slab_views(specs, device=dev)
    slab.fill_(0x5A)  # Poison uninitialized slab to prove write paths need no zero-init/reset.
    cache = SparseIndexerKeyCache.from_tensors(**views, block_tokens=4)
    ref = _alloc_cache(4, 32, 128, block_tokens=4, rope_dim=64, dtype=cache_dtype, device=dev)
    norm = Norm.rms(
        torch.randn((128,), device=dev, dtype=_BF16, generator=gen) * 0.1, weight_offset=1.0
    )
    return slab, cache, ref, norm


def _rand_rope(
    batch: int,
    seq_len: int,
    rope_dim: int | None,
    *,
    dtype: torch.dtype,
    device: torch.device,
    gen: torch.Generator,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    if rope_dim is None:
        return None, None
    return (
        torch.randn((batch, seq_len, rope_dim), device=device, dtype=dtype, generator=gen),
        torch.randn((batch, seq_len, rope_dim), device=device, dtype=dtype, generator=gen),
    )


def _update_and_check_ref(
    raw: torch.Tensor,
    cache_gpu: SparseIndexerKeyCache,
    cache_ref: SparseIndexerKeyCache,
    *,
    start_pos: int | torch.Tensor = 0,
    cos: torch.Tensor | None = None,
    sin: torch.Tensor | None = None,
    norm: Norm | None = None,
    check_launch: bool = False,
) -> torch.Tensor:
    if check_launch:
        with capture_triton_launches() as launched:
            nb_g = update_sparse_indexer_keys_(
                raw, cache_gpu, start_pos=start_pos, cos=cos, sin=sin, norm=norm
            )
        assert launched == ["sparse_indexer_compress_keys_kernel"]
    else:
        nb_g = update_sparse_indexer_keys_(
            raw, cache_gpu, start_pos=start_pos, cos=cos, sin=sin, norm=norm
        )
    nb_r = update_sparse_indexer_keys_reference_(
        raw, cache_ref, start_pos=start_pos, cos=cos, sin=sin, norm=norm
    )
    assert torch.equal(nb_g, nb_r)
    return nb_r


def _run_chunked_updates(
    raw: torch.Tensor,
    cache: SparseIndexerKeyCache,
    steps: Sequence[int],
    *,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    norm: Norm | None,
) -> None:
    pos = 0
    batch, dev = raw.shape[0], raw.device
    for step in steps:
        nb = update_sparse_indexer_keys_(
            raw[:, pos : pos + step],
            cache,
            start_pos=pos,
            cos=None if cos is None else cos[:, pos : pos + step],
            sin=None if sin is None else sin[:, pos : pos + step],
            norm=norm,
        )
        pos += step
        expected = min(pos // cache.block_tokens, cache.max_blocks)
        assert torch.equal(nb, torch.full((batch,), expected, dtype=torch.int32, device=dev))


def _assert_int8_exact_topk(
    dev: torch.device,
    gen: torch.Generator,
    dims: tuple[int, int, int, int, int, int, int],
    *,
    use_w: bool = False,
    win_l: int | None = None,
    q_off: int | torch.Tensor | None = None,
    nkb: torch.Tensor | None = None,
    positive_w: bool = False,
    return_open_tail: bool = True,
) -> None:
    """Verify lossless integer-valued Q + INT8 K gives bit-exact parity with ``reference.py``."""
    batch, seq_q, h_idx, d_idx, k_blocks, top_k, block_tokens = dims
    q_int = torch.randint(-64, 65, (batch, seq_q, h_idx, d_idx), device=dev, generator=gen)
    q_int[..., 0] = 127
    k_i8 = torch.randint(-64, 65, (batch, k_blocks, d_idx), device=dev, generator=gen).to(_I8)
    k_sc = torch.ones((batch, k_blocks), device=dev, dtype=_FP32)
    if not use_w:
        w = None
    elif positive_w:
        w = torch.rand((batch, seq_q, h_idx), device=dev, dtype=_FP32, generator=gen) + 0.1
    else:
        w = torch.randint(-3, 4, (batch, seq_q, h_idx), device=dev, generator=gen).to(_FP32)
    eff_q_off = (
        torch.full((batch,), k_blocks * block_tokens - seq_q, dtype=torch.int32, device=dev)
        if q_off is None
        else q_off
    )
    kw: dict[str, Any] = {
        "head_weights": w,
        "block_tokens": block_tokens,
        "scale": 1.0,
        "is_causal": True,
        "window_left": win_l,
        "query_offset": eff_q_off,
        "num_key_blocks": nkb,
        "return_open_tail": return_open_tail,
        "key_scales": k_sc,
    }
    with torch.inference_mode():
        got = sparse_indexer_topk(q_int.to(_BF16), k_i8, top_k, **kw)
        ref = sparse_indexer_topk_reference(q_int.to(_FP32), k_i8, top_k, **kw)
    for g, r in zip(got, ref, strict=True):
        assert torch.equal(g, r)


def _assert_topk_matches_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    top_k: int,
    *,
    exact: bool = True,
    tol: float = 2e-2,
    q_ref: torch.Tensor | None = None,
    **kwargs: Any,
) -> None:
    with torch.inference_mode():
        got = sparse_indexer_topk(q, k, top_k, **kwargs)
    ref = sparse_indexer_topk_reference(q if q_ref is None else q_ref, k, top_k, **kwargs)
    if exact:
        for g, r in zip(got, ref, strict=True):
            assert torch.equal(g, r)
        return
    if len(got) == 4:
        assert torch.equal(got[2], ref[2])
        assert torch.equal(got[3], ref[3])
    _assert_topk_close(
        got[0],
        got[1],
        ref[0],
        ref[1],
        query=q,
        key=k,
        head_weights=kwargs.get("head_weights"),
        scale=kwargs.get("scale"),
        tol=tol,
    )


def _assert_topk_cudagraph_replay(
    q: torch.Tensor,
    k: torch.Tensor,
    top_k: int,
    *,
    steps: int = 3,
    gen: torch.Generator | None = None,
    **kwargs: Any,
) -> None:
    """Capture ``sparse_indexer_topk`` in a CUDA Graph and assert exact eager parity on replay."""
    dev = q.device
    ids_buf = torch.empty((*q.shape[:2], top_k), dtype=torch.int32, device=dev)
    cnt_buf = torch.empty(q.shape[:2], dtype=torch.int32, device=dev)

    def _run() -> None:
        ids, cnt = sparse_indexer_topk(q, k, top_k, **kwargs)
        ids_buf.copy_(ids)
        cnt_buf.copy_(cnt)

    with torch.inference_mode():
        _run()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            _run()
        for _ in range(steps):
            q.normal_() if gen is None else q.normal_(generator=gen)
            graph.replay()
            torch.cuda.synchronize()
            e_ids, e_cnt = sparse_indexer_topk(q, k, top_k, **kwargs)
            assert torch.equal(ids_buf, e_ids)
            assert torch.equal(cnt_buf, e_cnt)


# ---------------------------------------------------------------------------
# Portable CPU / meta / FakeTensor / validation / AoS contract tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cache_dtype", [_BF16, _I8], ids=["bf16", "int8"])
def test_cache_cpu_staging_and_rejection_without_mutation(cache_dtype: torch.dtype) -> None:
    cache = _alloc_cache(2, 16, 128, block_tokens=4, rope_dim=64, dtype=cache_dtype, device="cpu")
    assert (cache.batch_size, cache.max_blocks, cache.head_dim) == (2, 16, 128)
    assert (cache.block_tokens, cache.tail_ring_size, cache.rope_dim) == (4, 16, 64)
    assert cache.dtype is cache_dtype
    assert cache.tail_keys is not None
    assert (tuple(cache.tail_keys.shape), cache.tail_keys.dtype) == ((2, 16, 128), _BF16)
    assert cache.tail_cos is not None
    assert tuple(cache.tail_cos.shape) == (2, 4, 64)
    if cache_dtype is _I8:
        assert cache.key_scales is not None
        assert (tuple(cache.key_scales.shape), cache.key_scales.dtype) == ((2, 16), _FP32)

    wrapped = SparseIndexerKeyCache.from_tensors(**cache.tensors(), block_tokens=4)
    assert wrapped.pooled_keys.data_ptr() == cache.pooled_keys.data_ptr()
    assert wrapped.key_scales is cache.key_scales

    before = tuple(t._version for t in cache.tensors().values())
    with pytest.raises(ValueError, match="supported CUDA or ROCm GPU"):
        update_sparse_indexer_keys_(
            torch.randn(2, 8, 128, dtype=_BF16),
            cache,
            cos=torch.randn(2, 8, 64, dtype=_BF16),
            sin=torch.randn(2, 8, 64, dtype=_BF16),
        )
    assert tuple(t._version for t in cache.tensors().values()) == before

    with pytest.raises(ValueError, match="supported CUDA or ROCm GPU"):
        sparse_indexer_topk(
            torch.randn(2, 4, 4, 128, dtype=_BF16),
            cache.pooled_keys,
            top_k=8,
            block_tokens=4,
            key_scales=cache.key_scales,
        )


def test_topk_and_cache_validation_errors() -> None:
    def m(*shape: int, dtype: torch.dtype = _BF16) -> torch.Tensor:
        return torch.empty(shape, dtype=dtype, device="meta")

    def c(*shape: int, dtype: torch.dtype = _BF16) -> torch.Tensor:
        return torch.empty(shape, dtype=dtype)

    qm, km, km_i8, ksm = (
        m(2, 4, 4, 128),
        m(2, 32, 128),
        m(2, 32, 128, dtype=_I8),
        m(2, 32, dtype=_FP32),
    )

    def _tk(pat: str, *args: Any, exc: type[Exception] = ValueError, **kw: Any) -> None:
        with pytest.raises(exc, match=pat):
            sparse_indexer_topk(*args, **kw)

    _tk("shape", qm[0], km, 8)
    _tk("dtype", qm.to(torch.int32), km.to(torch.int32), 8)
    _tk("d_idx", m(1, 2, 4, 257), m(1, 8, 257), 4)
    _tk("top_k", qm, km, -1)
    _tk("block_tokens", qm, km, 4, block_tokens=0)
    _tk("scale", qm, km, 4, scale=0.0)
    _tk("scale", qm, km, 4, scale=math.nan)
    _tk("window_left", qm, km, 4, window_left=-1)
    _tk("window_right", qm, km, 4, window_right=-2)
    _tk("is_causal", qm, km, 4, exc=TypeError, is_causal=1)
    _tk("head_weights", qm, km, 4, head_weights=m(2, 4, 8, dtype=_FP32))
    _tk(
        "contiguous last dimension",
        qm.transpose(-1, -2).transpose(-1, -2)[:, :, :, ::2],
        m(2, 32, 64),
        4,
    )
    _tk("negated or conjugated", qm._neg_view(), km, 4)
    _tk("key_scales is required", qm, km_i8, 8)
    _tk("key_scales is only valid", qm, km, 8, key_scales=ksm)
    _tk("key_scales must have dtype float32", qm, km_i8, 8, key_scales=m(2, 32))
    _tk("key_scales must have shape", qm, km_i8, 8, key_scales=m(2, 16, dtype=_FP32))
    with torch.enable_grad():
        _tk(
            "autograd",
            torch.randn(1, 2, 4, 64, requires_grad=True),
            torch.randn(1, 8, 64),
            exc=RuntimeError,
            top_k=4,
        )

    def _emp(pat: str, *args: Any, exc: type[Exception] = ValueError, **kw: Any) -> None:
        with pytest.raises(exc, match=pat):
            SparseIndexerKeyCache.empty(*args, device="cpu", **kw)

    _emp("tail_ring_size", 1, 4, 64, block_tokens=4, tail_ring_size=3)
    _emp("tail_ring_size", 1, 4, 64, block_tokens=4, tail_ring_size=6)
    _emp("tail_ring_size", 1, 4, 64, exc=TypeError, block_tokens=4, tail_ring_size=True)
    _emp("rope_dim", 1, 4, 64, block_tokens=4, rope_dim=63)
    _emp("tail_dtype", 1, 8, 64, dtype=_BF16, tail_dtype=_FP16)

    def _wrap(pat: str, pk: torch.Tensor, **kw: Any) -> None:
        with pytest.raises(ValueError, match=pat):
            SparseIndexerKeyCache.from_tensors(pk, **kw)

    pk_bf, pk_i8, tk_i8 = c(1, 4, 64), c(2, 16, 128, dtype=_I8), c(2, 16, 128)
    buf = torch.zeros((1, 8, 64), dtype=_BF16)
    _wrap("tail_keys is required", pk_bf, block_tokens=4)
    _wrap("ring size", pk_bf, block_tokens=4, tail_keys=c(1, 6, 64))
    _wrap(
        "tail_cos must have shape",
        pk_bf,
        block_tokens=4,
        tail_keys=c(1, 16, 64),
        tail_cos=c(1, 2, 32),
        tail_sin=c(1, 2, 32),
    )
    _wrap("must not overlap", buf[:, :4, :], block_tokens=4, tail_keys=buf[:, 2:6, :])
    _wrap("key_scales is required", pk_i8, block_tokens=4, tail_keys=tk_i8)
    _wrap("key_scales is only valid", c(2, 16, 128), block_tokens=1, key_scales=torch.ones((2, 16)))
    _wrap(
        "key_scales must have dtype float32",
        pk_i8,
        block_tokens=4,
        tail_keys=tk_i8,
        key_scales=torch.ones((2, 16), dtype=_BF16),
    )
    _wrap(
        "key_scales must have shape",
        pk_i8,
        block_tokens=4,
        tail_keys=tk_i8,
        key_scales=torch.ones((2, 8)),
    )
    _wrap(
        "must not have overlapping internal strides",
        pk_i8,
        block_tokens=4,
        tail_keys=tk_i8,
        key_scales=torch.ones((1, 16)).expand(2, 16),
    )


def test_key_compression_validation_errors() -> None:
    def z(*shape: int, dtype: torch.dtype = _BF16, **kw: Any) -> torch.Tensor:
        return torch.zeros(shape, dtype=dtype, **kw)

    cache = SparseIndexerKeyCache.empty(1, 8, 64, block_tokens=4, device="cpu")
    raw, cos = z(1, 4, 64), z(1, 4, 64)

    def _u(
        pat: str,
        rk: torch.Tensor = raw,
        dst: SparseIndexerKeyCache = cache,
        *,
        exc: type[Exception] = ValueError,
        **kw: Any,
    ) -> None:
        with pytest.raises(exc, match=pat):
            update_sparse_indexer_keys_(rk, dst, **kw)

    _u("must not overlap", cache.pooled_keys[:, :4, :])
    _u("start_pos", start_pos=-1)
    _u("start_pos", exc=TypeError, start_pos=True)
    _u("start_pos must have dtype int32", start_pos=z(1, dtype=torch.int64))
    _u("start_pos must have shape", start_pos=z(2, dtype=torch.int32))
    _u("start_pos must be on", start_pos=torch.empty((1,), dtype=torch.int32, device="meta"))
    _u("start_pos must not overlap", start_pos=cache.pooled_keys.view(torch.int32).reshape(-1)[:1])
    _u(r"cache\.tail_cos and cache\.tail_sin are required", cos=cos, sin=cos)
    _u("norm must be a Norm or None", exc=TypeError, norm="layer")
    _u(r"norm\.bias must have shape", norm=Norm.layer(bias=z(32)))
    _u(r"norm\.bias must have shape", norm=Norm.layer(bias=z(1, 64)))
    _u(r"norm\.bias dtype must be", norm=Norm.layer(bias=z(64, dtype=torch.int32)))
    _u(
        r"norm\.bias must be on",
        norm=Norm.layer(bias=torch.empty((64,), dtype=_BF16, device="meta")),
    )
    _u(r"norm\.bias must have a contiguous last dimension", norm=Norm.layer(bias=z(128)[::2]))
    _u(r"norm\.bias must not overlap", norm=Norm.layer(bias=cache.pooled_keys[0, 0]))
    _u("autograd", exc=RuntimeError, norm=Norm.layer(bias=z(64, dtype=_FP32, requires_grad=True)))
    with forward_ad.dual_level():
        _u(
            "autograd",
            exc=RuntimeError,
            norm=Norm.layer(bias=forward_ad.make_dual(z(64, dtype=_FP32), torch.ones((64,)))),
        )

    i8_c = _alloc_cache(2, 16, 128, dtype=_I8, device="cpu")
    _u("raw_keys must have dtype", z(2, 4, 128, dtype=_I8), i8_c)
    _u(r"must match cache\.tail_keys dtype", torch.randn((2, 4, 128), dtype=_FP16), i8_c)
    shared = torch.empty((2 * 16 * 64,), dtype=_FP32)
    alias_c = SparseIndexerKeyCache.from_tensors(
        torch.empty((2, 16, 64), dtype=_I8), block_tokens=1, key_scales=shared[:32].view(2, 16)
    )
    _u("must not overlap", shared[: 2 * 4 * 64].view(2, 4, 64), alias_c)


def test_meta_and_fake_tensor_tracing() -> None:
    def m(*shape: int, dtype: torch.dtype = _BF16) -> torch.Tensor:
        return torch.empty(shape, dtype=dtype, device="meta")

    q, k, w = m(2, 7, 16, 256), m(2, 64, 256), m(2, 7, 16, dtype=_FP32)
    ids, cnt = sparse_indexer_topk(q, k, top_k=12, head_weights=w, block_tokens=4)
    assert (ids.shape, ids.dtype, ids.device.type) == ((2, 7, 12), torch.int32, "meta")
    assert (cnt.shape, cnt.dtype) == ((2, 7), torch.int32)
    assert tuple(
        t.shape for t in sparse_indexer_topk(q, k, 12, block_tokens=4, return_open_tail=True)
    ) == (
        (2, 7, 12),
        (2, 7),
        (2, 7),
        (2, 7),
    )

    out_i8 = sparse_indexer_topk(
        m(2, 4, 4, 128),
        m(2, 32, 128, dtype=_I8),
        8,
        block_tokens=4,
        return_open_tail=True,
        key_scales=m(2, 32, dtype=_FP32),
    )
    assert (out_i8[0].device.type, *(t.shape for t in out_i8)) == (
        "meta",
        (2, 4, 8),
        (2, 4),
        (2, 4),
        (2, 4),
    )

    raw_m, cos_m, sp_m = m(2, 9, 256), m(1, 9, 128), m(2, dtype=torch.int32)
    for cache_m, norm_m in (
        (_alloc_cache(2, 64, 256, block_tokens=4, rope_dim=128, device="meta"), None),
        (
            _alloc_cache(2, 64, 256, block_tokens=1, rope_dim=128, device="meta"),
            Norm.layer(m(256, dtype=_FP32), m(256, dtype=_FP32)),
        ),
        (_alloc_cache(2, 32, 256, block_tokens=4, rope_dim=128, dtype=_I8, device="meta"), None),
    ):
        eff = update_sparse_indexer_keys_(
            raw_m, cache_m, start_pos=sp_m, cos=cos_m, sin=cos_m, norm=norm_m
        )
        assert (eff.shape, eff.dtype, eff.device.type) == ((2,), torch.int32, "meta")

    shape_env = ShapeEnv()
    with FakeTensorMode(shape_env=shape_env):
        sym_q = shape_env.create_unbacked_symint()
        torch._check(sym_q >= 1)

        def f(*shape: Any, dtype: torch.dtype = _BF16) -> torch.Tensor:
            return torch.empty(shape, dtype=dtype, device="cuda")

        fq = f(2, sym_q, 4, 128)
        assert tuple(
            t.shape
            for t in sparse_indexer_topk(
                fq, f(2, 128, 128), 32, block_tokens=4, return_open_tail=True
            )
        ) == (
            (2, sym_q, 32),
            (2, sym_q),
            (2, sym_q),
            (2, sym_q),
        )
        assert tuple(
            t.shape
            for t in sparse_indexer_topk(
                fq, f(2, 64, 128, dtype=_I8), 16, block_tokens=4, key_scales=f(2, 64, dtype=_FP32)
            )
        ) == ((2, sym_q, 16), (2, sym_q))

        fcache = _alloc_cache(2, 128, 128, block_tokens=4, rope_dim=64, device="cuda")
        fraw, fcos, fsp = f(2, sym_q, 128), f(2, sym_q, 64), f(2, dtype=torch.int32)
        for fnorm in (None, Norm.layer(f(128), f(128))):
            f_nb = update_sparse_indexer_keys_(
                fraw, fcache, start_pos=fsp, cos=fcos, sin=fcos, norm=fnorm
            )
            assert (f_nb.shape, f_nb.dtype) == ((2,), torch.int32)


def test_sparse_indexer_storage_specs_and_tensors_contracts() -> None:
    """Verify storage_specs matches empty().tensors() and rejects invalid configs."""
    configs: list[dict[str, Any]] = [
        {"batch_size": 4, "max_blocks": 32, "head_dim": 128, "block_tokens": 4, "rope_dim": 64},
        {
            "batch_size": 4,
            "max_blocks": 32,
            "head_dim": 128,
            "block_tokens": 4,
            "tail_ring_size": 16,
            "rope_dim": 64,
            "dtype": _I8,
            "tail_dtype": _FP16,
            "rope_dtype": _FP32,
        },
        {"batch_size": 3, "max_blocks": 16, "head_dim": 64, "block_tokens": 1, "rope_dim": 32},
        {"batch_size": 2, "max_blocks": 8, "head_dim": 64, "block_tokens": 4, "rope_dim": None},
        {"batch_size": 0, "max_blocks": 0, "head_dim": 64, "block_tokens": 4, "rope_dim": 32},
    ]
    for cfg in configs:
        specs = sparse_indexer_storage_specs(**cfg)
        assert specs == SparseIndexerKeyCache.storage_specs(**cfg)
        assert "num_tokens" not in specs
        tensors = SparseIndexerKeyCache.empty(**cfg, device="cpu").tensors()
        assert set(tensors.keys()) == set(specs.keys())
        for name, (shape, dtype) in specs.items():
            assert (tuple(tensors[name].shape), tensors[name].dtype) == (shape, dtype)
        assert (
            SparseIndexerKeyCache.from_tensors(**tensors, block_tokens=cfg["block_tokens"])
            .tensors()
            .keys()
            == tensors.keys()
        )

    for pat, args, kw in (
        ("batch_size", (-1, 8, 64), {}),
        ("max_blocks", (1, -1, 64), {}),
        ("head_dim", (1, 8, 257), {}),
        ("tail_ring_size", (1, 8, 64), {"block_tokens": 4, "tail_ring_size": 6}),
        ("rope_dim", (1, 8, 64), {"rope_dim": 63}),
        ("tail_dtype", (1, 8, 64), {"dtype": _BF16, "tail_dtype": _FP16}),
    ):
        with pytest.raises(ValueError, match=pat):
            sparse_indexer_storage_specs(*args, **kw)


def test_sparse_indexer_aos_slab_and_slice_contracts() -> None:
    """Verify PageCache-style AoS slab wrapping, slice(), padded inner dims, and overlap checks."""
    for dev in ("cpu", "meta"):
        specs = sparse_indexer_storage_specs(
            4, 16, 128, block_tokens=4, tail_ring_size=16, rope_dim=64, dtype=_I8, tail_dtype=_BF16
        )
        _slab, views = _pack_aos_slab_views(specs, device=dev)
        assert views["pooled_keys"].stride(0) > 16 * 128
        packed = SparseIndexerKeyCache.from_tensors(**views, block_tokens=4)
        assert (packed.batch_size, packed.tail_ring_size) == (4, 16)
        assert (
            packed.slice(2, 3).batch_size,
            packed.slice(0, 3).batch_size,
            packed.slice(2, 2).batch_size,
        ) == (1, 3, 0)
        if dev == "cpu":
            for name, full_t in packed.tensors().items():
                assert packed.slice(0, 3).tensors()[name].data_ptr() == full_t.data_ptr()

        slab_p = torch.empty((4, 4096), dtype=torch.uint8, device=dev)
        cache_p = SparseIndexerKeyCache.from_tensors(
            slab_p[:, :2048].view(_BF16).view(4, 8, 128)[:, :, :64], block_tokens=1
        )
        assert cache_p.batch_size == 4
        if dev == "meta":
            assert update_sparse_indexer_keys_(
                slab_p[:, 2112:2368].view(_BF16).view(4, 2, 64), cache_p
            ).shape == (4,)
        with pytest.raises(ValueError, match=r"raw_keys must not overlap cache\.pooled_keys"):
            update_sparse_indexer_keys_(slab_p[:, :256].view(_BF16).view(4, 2, 64), cache_p)

    base = SparseIndexerKeyCache.empty(3, 8, 64, block_tokens=4, device="cpu")
    for exc_t, pat, s, e in (
        (TypeError, "start", False, 2),
        (ValueError, "start", -1, 2),
        (ValueError, "start <= end", 2, 1),
        (ValueError, "exceeds batch_size", 0, 4),
    ):
        with pytest.raises(exc_t, match=pat):
            base.slice(s, e)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="overlapping internal strides"):
        SparseIndexerKeyCache.from_tensors(
            torch.empty((4, 8, 64), dtype=_BF16),
            block_tokens=4,
            tail_keys=torch.zeros((1, 4, 64), dtype=_BF16).expand(4, 4, 64),
        )
    slab = torch.empty((4, 2048), dtype=torch.uint8)
    with pytest.raises(ValueError, match="must not overlap"):
        SparseIndexerKeyCache.from_tensors(
            slab[:, :1024].view(_BF16).view(4, 8, 64),
            block_tokens=4,
            tail_keys=slab[:, 512:1024].view(_BF16).view(4, 4, 64),
        )


# ---------------------------------------------------------------------------
# Live GPU sparse_indexer_topk parity, ties, regimes, and edge cases
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@_REQUIRE_GPU
@pytest.mark.parametrize(
    ("h_idx", "d_idx", "block_tokens", "weighted", "dtype"),
    [
        pytest.param(4, 128, 4, False, _BF16, id="flash-next-h4-d128-bf16"),
        pytest.param(4, 256, 4, False, _BF16, id="qwen4-moe-h4-d256-bf16"),
        pytest.param(16, 256, 4, False, _BF16, id="qwen4-dense-h16-d256-bf16"),
        pytest.param(16, 256, 4, False, _FP16, id="qwen4-dense-h16-d256-fp16"),
        pytest.param(4, 128, 4, False, _FP32, id="qwen4-h4-d128-fp32"),
        pytest.param(32, 128, 1, True, _BF16, id="dsa-h32-d128-weighted"),
        pytest.param(64, 128, 1, True, _BF16, id="dsa-h64-d128-weighted"),
        pytest.param(6, 96, 4, True, _FP32, id="nonpow2-h6-d96-fp32"),
        pytest.param(96, 128, 1, True, _BF16, id="multi-h-chunk-h96-d128"),
    ],
)
def test_sparse_indexer_topk_shapes_and_weights_parity(
    h_idx: int, d_idx: int, block_tokens: int, weighted: bool, dtype: torch.dtype
) -> None:
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev).manual_seed(1234 + h_idx * 17 + d_idx)
    q = torch.randn((2, 23, h_idx, d_idx), device=dev, dtype=dtype, generator=gen)
    k = torch.randn((2, 192, d_idx), device=dev, dtype=dtype, generator=gen)
    w = torch.randn((2, 23, h_idx), device=dev, dtype=_FP32, generator=gen) if weighted else None
    _assert_topk_matches_ref(
        q,
        k,
        32,
        exact=False,
        tol=1e-5 if dtype is _FP32 else 2e-2,
        head_weights=w,
        block_tokens=block_tokens,
        is_causal=True,
        query_offset=192 * block_tokens - 23,
        return_open_tail=True,
    )


@pytest.mark.gpu
@_REQUIRE_GPU
def test_sparse_indexer_topk_ties_short_seq_and_empty_edges() -> None:
    dev = torch.device("cuda:0")
    q_neg = torch.ones((1, 3, 4, 128), device=dev, dtype=_FP32)
    k_neg = -torch.ones((1, 64, 128), device=dev, dtype=_FP32)

    # 1. All-zero ReLU scores, 2. Spikes + 0.0 tie field, 3. Signed negative weights
    k_mix = -torch.ones((1, 100, 128), device=dev, dtype=_FP32)
    k_mix[0, [7, 29, 51, 88, 99]] = 2.0
    k_pos = (
        torch.arange(1, 41, device=dev, dtype=_FP32).view(1, 40, 1).expand(1, 40, 128).contiguous()
    )
    with torch.inference_mode():
        ids, cnt = sparse_indexer_topk(q_neg, k_neg, top_k=12, is_causal=False)
        ids_m, cnt_m = sparse_indexer_topk(q_neg[:, :1], k_mix, top_k=10, is_causal=False)
        ids_w, cnt_w = sparse_indexer_topk(
            q_neg[:, :1],
            k_pos,
            top_k=8,
            head_weights=-torch.ones((1, 1, 4), device=dev),
            is_causal=False,
        )
    assert torch.equal(
        ids, torch.arange(12, device=dev, dtype=torch.int32).view(1, 1, 12).expand(1, 3, 12)
    )
    assert torch.equal(cnt, torch.full((1, 3), 12, dtype=torch.int32, device=dev))
    assert torch.equal(
        ids_m, torch.tensor([[[0, 1, 2, 3, 4, 7, 29, 51, 88, 99]]], dtype=torch.int32, device=dev)
    )
    assert torch.equal(cnt_m, torch.tensor([[10]], dtype=torch.int32, device=dev))
    assert torch.equal(ids_w, torch.arange(8, device=dev, dtype=torch.int32).view(1, 1, 8))
    assert torch.equal(cnt_w, torch.tensor([[8]], dtype=torch.int32, device=dev))

    # 4. Short-sequence bypass & Qwen4 512*4 + 3 = 2051 open-tail zero-duplication contract
    with torch.inference_mode():
        ids_q, cnt_q, ts_q, tl_q = sparse_indexer_topk(
            torch.randn((1, 5, 4, 128), device=dev, dtype=_BF16),
            torch.randn((1, 513, 128), device=dev, dtype=_BF16),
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
        blk_t = (ids_q[0, qi].unsqueeze(-1) * 4 + torch.arange(4, device=dev)).reshape(-1)
        tail_t = torch.arange(
            int(ts_q[0, qi].item()), int(ts_q[0, qi].item()) + int(tl_q[0, qi].item()), device=dev
        )
        all_t = torch.cat((blk_t, tail_t))
        assert all_t.numel() == 2048 + qi + 1
        assert torch.unique(all_t).numel() == all_t.numel()

    # 5. Empty sets, K_blocks==0, top_k==0, B==0, Q==0, causal q=0..2 with block_tokens=4
    with torch.inference_mode():
        e_ids, e_cnt, e_ts, e_tl = sparse_indexer_topk(
            q_neg[:, :3],
            k_neg[:, :10],
            top_k=4,
            block_tokens=4,
            is_causal=True,
            return_open_tail=True,
        )
        z_ids, z_cnt = sparse_indexer_topk(q_neg[:, :2], k_neg[:, :0], top_k=4, block_tokens=4)
        tk0_ids, tk0_cnt = sparse_indexer_topk(q_neg[:, :2], k_neg, top_k=0)
        b0_ids, b0_cnt = sparse_indexer_topk(q_neg[:0], k_neg[:0], top_k=4)
        q0_ids, q0_cnt = sparse_indexer_topk(q_neg[:, :0], k_neg, top_k=4)
    assert torch.equal(e_cnt, torch.zeros((1, 3), dtype=torch.int32, device=dev))
    assert torch.equal(e_ids, torch.full((1, 3, 4), -1, dtype=torch.int32, device=dev))
    assert torch.equal(e_ts, torch.zeros((1, 3), dtype=torch.int32, device=dev))
    assert torch.equal(e_tl, torch.tensor([[1, 2, 3]], dtype=torch.int32, device=dev))
    assert torch.equal(z_ids, torch.full((1, 2, 4), -1, dtype=torch.int32, device=dev))
    assert torch.equal(z_cnt, torch.zeros((1, 2), dtype=torch.int32, device=dev))
    assert tk0_ids.shape == (1, 2, 0)
    assert torch.equal(tk0_cnt, torch.zeros((1, 2), dtype=torch.int32, device=dev))
    assert (b0_ids.shape, b0_cnt.shape, q0_ids.shape, q0_cnt.shape) == (
        (0, 3, 4),
        (0, 3),
        (1, 0, 4),
        (1, 0),
    )


@pytest.mark.gpu
@_REQUIRE_GPU
def test_sparse_indexer_topk_windows_variable_batch_and_strided() -> None:
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev).manual_seed(42)
    q = torch.randn((3, 18, 8, 128), device=dev, dtype=_FP32, generator=gen)[:, ::2, ::2, :]
    k = torch.randn((3, 256, 128), device=dev, dtype=_FP32, generator=gen)[:, ::2, :]
    w = torch.randn((3, 18, 8), device=dev, dtype=_FP32, generator=gen)[:, ::2, ::2]
    q_off = torch.tensor([0, 40, 400], dtype=torch.int32, device=dev)
    nkb = torch.tensor([0, 12, 110], dtype=torch.int32, device=dev)

    for is_causal, win_l, win_r in (
        (True, None, None),
        (True, 64, 16),
        (True, 0, None),
        (False, 80, 20),
        (False, None, None),
    ):
        _assert_topk_matches_ref(
            q,
            k,
            16,
            exact=False,
            tol=1e-5,
            head_weights=w,
            block_tokens=4,
            is_causal=is_causal,
            window_left=win_l,
            window_right=win_r,
            query_offset=q_off,
            num_key_blocks=nkb,
            return_open_tail=True,
        )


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
    seq_q: int, h_idx: int, d_idx: int, k_blocks: int, top_k: int, weighted: bool
) -> None:
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev).manual_seed(999 + seq_q + h_idx)
    q = torch.randn((1, seq_q, h_idx, d_idx), device=dev, dtype=_BF16, generator=gen)
    k = torch.randn((1, k_blocks, d_idx), device=dev, dtype=_BF16, generator=gen)
    w = torch.randn((1, seq_q, h_idx), device=dev, dtype=_FP32, generator=gen) if weighted else None
    bt = 1 if weighted else 4
    q_off = k_blocks * bt - seq_q

    with torch.inference_mode():
        got_ids, got_cnt, got_ts, got_tl = sparse_indexer_topk(
            q,
            k,
            top_k,
            head_weights=w,
            block_tokens=bt,
            is_causal=True,
            query_offset=q_off,
            return_open_tail=True,
        )
    rows = (
        list(range(seq_q))
        if seq_q <= 8
        else sorted({0, 1, 63, 64, 65, 127, 128, 255, 256, seq_q - 1} & set(range(seq_q)))
    )
    for qi in rows:
        qs, ws = q[:, qi : qi + 1], None if w is None else w[:, qi : qi + 1]
        ref_ids, ref_cnt, ref_ts, ref_tl = sparse_indexer_topk_reference(
            qs,
            k,
            top_k,
            head_weights=ws,
            block_tokens=bt,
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
            query=qs,
            key=k,
            head_weights=ws,
            tol=2e-2,
        )


@pytest.mark.gpu
@_REQUIRE_GPU
@pytest.mark.parametrize("k_blocks", [16384, 32768], ids=["1cta-16k", "parallel-hist-32k"])
def test_sparse_indexer_topk_split_row_tie_boundary_determinism(k_blocks: int) -> None:
    """Verify exact ascending-ID tie-breaking across fast-path, exact-zero, and overflow ties."""
    dev = torch.device("cuda:0")
    q = torch.ones((1, 1, 4, 128), device=dev, dtype=_FP32)
    spikes = [500, 1024, 3000, 4096, 7777, 8192, 12000, 15000, k_blocks - 50, k_blocks - 1]
    k_zero = -torch.ones((1, k_blocks, 128), device=dev, dtype=_FP32)
    k_med, k_ovf = k_zero.clone(), k_zero.clone()
    k_med[0, 17 : 17 + 1000 * 15 : 15] = 0.75
    k_ovf[0, 100:12100] = 0.75
    for k_case in (k_zero, k_med, k_ovf):
        k_case[0, spikes] = 1.5
        _assert_topk_matches_ref(q, k_case, 512, is_causal=False)


@pytest.mark.gpu
@_REQUIRE_GPU
@pytest.mark.parametrize(
    ("seq_q", "h_idx", "d_idx", "block_tokens", "weighted", "q_dtype"),
    [
        pytest.param(1, 4, 128, 4, False, _BF16, id="dec-h4-d128-bf16"),
        pytest.param(1, 4, 256, 4, False, _BF16, id="dec-h4-d256-bf16"),
        pytest.param(4, 16, 256, 4, True, _FP16, id="mtp-h16-d256-weighted-fp16"),
        pytest.param(2, 3, 13, 4, True, _FP32, id="nonpow2-h3-d13-weighted-fp32"),
        pytest.param(23, 4, 256, 4, False, _BF16, id="prefill-h4-d256-bf16"),
        pytest.param(3, 64, 128, 1, True, _BF16, id="dsa-h64-d128-weighted"),
        pytest.param(3, 96, 128, 1, True, _BF16, id="multi-h96-d128-weighted"),
    ],
)
def test_sparse_indexer_topk_int8_exact_integer_parity(
    seq_q: int, h_idx: int, d_idx: int, block_tokens: int, weighted: bool, q_dtype: torch.dtype
) -> None:
    """Integer-valued queries quantize losslessly to INT8, giving exact parity with reference.py."""
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev).manual_seed(777 + seq_q * 13 + h_idx * 7 + d_idx)
    q_int = torch.randint(-12, 13, (2, seq_q, h_idx, d_idx), device=dev, generator=gen)
    q_int[..., 0] = 127
    q_int[0, 0, 0, :] = 0  # Exercise all-zero query head guard
    k = torch.randint(-64, 65, (2, 192, d_idx), device=dev, generator=gen).to(_I8)
    k_scales = torch.randint(1, 9, (2, 192), device=dev, generator=gen).to(_FP32) * 0.125
    k_scales[0, 5] = 0.0  # Exercise zero-scale block guard
    w = (
        torch.randint(-3, 4, (2, seq_q, h_idx), device=dev, generator=gen).to(_FP32)
        if weighted
        else None
    )
    kw: dict[str, Any] = {
        "head_weights": w,
        "block_tokens": block_tokens,
        "is_causal": True,
        "window_left": 256,
        "query_offset": torch.tensor(
            [192 * block_tokens - seq_q, 192 * block_tokens - 20], dtype=torch.int32, device=dev
        ),
        "num_key_blocks": torch.tensor([192, 181], dtype=torch.int32, device=dev),
        "return_open_tail": True,
        "key_scales": k_scales,
    }
    with torch.inference_mode():
        got = sparse_indexer_topk(q_int.to(q_dtype), k, 32, **kw)
        ref = sparse_indexer_topk_reference(q_int.to(q_dtype), k, 32, **kw)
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
    q = torch.randn((1, seq_q, h_idx, 256), device=dev, dtype=_BF16, generator=gen)
    k_fp = torch.randn((1, k_blocks, 256), device=dev, dtype=_BF16, generator=gen)
    k_scales = k_fp.float().abs().amax(dim=-1) / 127.0
    inv = torch.where(k_scales > 0.0, 1.0 / k_scales, torch.zeros_like(k_scales))
    k_i8 = (k_fp.float() * inv.unsqueeze(-1)).round().clamp(-127.0, 127.0).to(_I8)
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
            torch.zeros((1, k_blocks, 256), dtype=_I8, device=dev),
            top_k,
            block_tokens=4,
            is_causal=True,
            query_offset=q_off,
            key_scales=torch.zeros((1, k_blocks), dtype=_FP32, device=dev),
        )
    assert torch.equal(got_cnt, bf_cnt)
    for qi in range(seq_q):
        row = got_ids[0, qi].tolist()
        assert row == sorted(set(row))
        assert row[0] >= 0
        assert row[-1] < k_blocks
        overlap = len(set(row) & set(bf_ids[0, qi].tolist())) / top_k
        assert overlap >= 0.96, f"INT8 top-{top_k} recall too low at q={qi}: {overlap:.4f}"
    assert torch.equal(z_cnt, torch.full((1, seq_q), top_k, dtype=torch.int32, device=dev))
    assert torch.equal(
        z_ids,
        torch.arange(top_k, dtype=torch.int32, device=dev)
        .view(1, 1, top_k)
        .expand(1, seq_q, top_k),
    )


@pytest.mark.gpu
@_REQUIRE_GPU
def test_sparse_indexer_topk_int8_fused_mtp_qsubs_d256_and_pdl_parity() -> None:
    """Verify exact INT8 parity across fused score+hist, MTP, Q_SUBS K-reuse, D>128, and PDL."""
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev).manual_seed(9101)

    # 1. Fused score+hist decode (Q=1), MTP (Q>1), short-row skip, non-pow2, and DSA (H=64)
    for dims, use_w, wl, short in (
        ((1, 1, 4, 128, 8192, 512, 4), False, None, False),
        ((1, 1, 4, 128, 8192, 512, 4), False, None, True),
        ((1, 1, 5, 96, 8192, 128, 4), True, 4096, False),
        ((1, 1, 64, 128, 16384, 2048, 1), True, None, False),
        ((1, 4, 4, 128, 16384, 512, 4), False, 16384, False),
        ((2, 2, 5, 96, 8192, 128, 4), True, 4096, False),
    ):
        b, _, _, _, kb, tk, _ = dims
        nkb = torch.tensor(
            [tk // 2] if short else ([tk // 2, kb - 7] if b == 2 else [kb - 3]),
            dtype=torch.int32,
            device=dev,
        )
        _assert_int8_exact_topk(dev, gen, dims, use_w=use_w, win_l=wl, nkb=nkb)

    # 2. Q_SUBS > 1 K-reuse tiles (DSA H=64 Q_SUBS=16 & Qwen4 H=4 Q_SUBS=2, mixed short/deep batch)
    for dims, wl, use_w in (
        ((2, 36, 64, 128, 512, 16, 1), 256, True),
        ((2, 40, 4, 128, 512, 32, 4), 128, False),
    ):
        _assert_int8_exact_topk(
            dev,
            gen,
            dims,
            use_w=use_w,
            win_l=wl,
            q_off=torch.tensor([0, 512 * dims[6] - dims[1]], dtype=torch.int32, device=dev),
            nkb=torch.tensor([502, 512], dtype=torch.int32, device=dev),
        )

    # 3. D>128 (D=192/256) single-tile 8-bit, medium parallel, long 3-kernel, and batched M=1
    for dims, use_w, wl in (
        ((1, 1, 4, 256, 1024, 512, 4), False, None),
        ((1, 1, 16, 256, 2048, 512, 4), True, 4096),
        ((2, 1, 6, 192, 4096, 512, 4), True, 8192),
        ((1, 1, 4, 256, 8192, 512, 4), False, None),
        ((4, 1, 16, 256, 16384, 512, 4), True, 32768),
        ((2, 1, 5, 192, 16384, 256, 4), True, None),
        ((2, 1, 16, 256, 32768, 512, 4), False, 65536),
    ):
        b, _, _, _, kb, tk, _ = dims
        nkb = torch.tensor(
            [tk // 2, *(kb - 3 - i for i in range(1, b))] if b >= 2 else [kb - 3],
            dtype=torch.int32,
            device=dev,
        )
        _assert_int8_exact_topk(dev, gen, dims, use_w=use_w, win_l=wl, nkb=nkb)

    # 4. Non-fused MTP M=4 PDL chains (INT8 K=8192/16384 + BF16 K=16384)
    for kb in (8192, 16384):
        _assert_int8_exact_topk(
            dev,
            gen,
            (1, 4, 4, 256, kb, 512, 4),
            use_w=True,
            positive_w=True,
            q_off=kb * 4 - 4,
            return_open_tail=False,
        )
    _assert_topk_matches_ref(
        torch.randn((1, 4, 4, 128), device=dev, dtype=_BF16, generator=gen),
        torch.randn((1, 16384, 128), device=dev, dtype=_BF16, generator=gen),
        512,
        exact=False,
        tol=5e-2,
        head_weights=torch.rand((1, 4, 4), device=dev, dtype=_FP32, generator=gen) + 0.1,
        block_tokens=4,
        is_causal=True,
        query_offset=16384 * 4 - 4,
    )


@pytest.mark.gpu
@_REQUIRE_GPU
def test_sparse_indexer_topk_inreg_finalize_float_and_tie_edges() -> None:
    """Verify in-register Stage 3 finalize on float MTP, exact-boundary, and tie-break edges."""
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev).manual_seed(9102)

    for dt in (_BF16, _FP16):
        _assert_topk_matches_ref(
            torch.randn((1, 4, 4, 128), device=dev, dtype=dt, generator=gen),
            torch.randn((1, 16384, 128), device=dev, dtype=dt, generator=gen),
            512,
            exact=False,
            tol=2e-2,
            block_tokens=4,
            is_causal=True,
            window_left=32768,
            query_offset=16384 * 4 - 4,
            return_open_tail=True,
        )

    k_blocks, top_k = 16384, 512
    q_tie = torch.ones((1, 1, 4, 128), device=dev, dtype=_BF16)
    k_sc = torch.ones((1, k_blocks), device=dev, dtype=_FP32)

    k_exact = torch.full((1, k_blocks, 128), -127, device=dev, dtype=_I8)
    chosen = torch.arange(5, 5 + top_k * 17, 17, device=dev)
    k_exact[0, chosen] = 127
    with torch.inference_mode():
        e_ids, e_cnt = sparse_indexer_topk(
            q_tie, k_exact, top_k, is_causal=False, scale=1.0, key_scales=k_sc
        )
    assert torch.equal(e_cnt, torch.tensor([[top_k]], dtype=torch.int32, device=dev))
    assert torch.equal(e_ids[0, 0], chosen.to(torch.int32))

    k_mod = torch.full((1, k_blocks, 128), -127, device=dev, dtype=_I8)
    k_mod[0, 11 : 11 + 1000 * 13 : 13] = 40
    k_mod[0, [100, 5000, 15000]] = 120
    _assert_topk_matches_ref(
        q_tie, k_mod, top_k, q_ref=q_tie.float(), is_causal=False, scale=1.0, key_scales=k_sc
    )


@pytest.mark.gpu
@_REQUIRE_GPU
def test_sparse_indexer_topk_2pass_1cta_all_branches_determinism() -> None:
    """Verify exact determinism across every branch of 2-pass 1-CTA radix selection."""
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev).manual_seed(9303)
    seq_q, k_blocks, top_k = 200, 8192, 256

    k = torch.zeros((1, k_blocks, 128), device=dev, dtype=_FP32)
    k[0, :, 0] = torch.rand((k_blocks,), device=dev, generator=gen) * 10.0 + 0.1
    k[0, torch.arange(7, 7 + top_k * 29, 29, device=dev), 1] = 100.0
    k[0, [50, 999, 4096, 7000, 8191], 2] = 50.0
    k[0, 13 : 13 + 800 * 9 : 9, 3] = 5.0
    k[0, 100 : 100 + 20 * 300 : 300, 3] = 20.0
    k[0, 5 : 5 + 2500 * 3 : 3, 4] = 5.0
    k[0, [2, 1000, 6000], 4] = 20.0
    k[0, 100:6100, 5] = 5.0
    k[0, [10, 4000, 7900], 5] = 20.0

    q = torch.zeros((1, seq_q, 4, 128), device=dev, dtype=_FP32)
    for r in range(seq_q):
        q[0, r, 0, r % 6] = 1.0

    with torch.inference_mode():
        got_ids, got_cnt = sparse_indexer_topk(q, k, top_k, is_causal=False, scale=1.0)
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
    for r in range(6):
        ref_ids, ref_cnt = sparse_indexer_topk_reference(
            q[:, r : r + 1], k, top_k, is_causal=False, scale=1.0
        )
        assert torch.equal(got_cnt[:, r : r + 1], ref_cnt), f"branch {r} count mismatch"
        assert torch.equal(got_ids[:, r : r + 1], ref_ids), f"branch {r} ids mismatch"
    for r in (0, 1, 2, 3, 4, 5, seq_q - 1):
        r_ids, r_cnt, r_ts, r_tl = sparse_indexer_topk_reference(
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
        assert torch.equal(w_cnt[:, r : r + 1], r_cnt)
        assert torch.equal(w_ts[:, r : r + 1], r_ts)
        assert torch.equal(w_tl[:, r : r + 1], r_tl)
        assert torch.equal(w_ids[:, r : r + 1], r_ids)


@pytest.mark.gpu
@_REQUIRE_GPU
@pytest.mark.parametrize("k_blocks", [4096, 8192, 16384])
def test_sparse_indexer_topk_d256_tie_determinism_and_graph_replay(k_blocks: int) -> None:
    """Verify exact tie determinism and CUDA/HIP Graph replay at K=4096/8192 (8-bit) and K=16384."""
    dev = torch.device("cuda:0")
    top_k = 512
    q_tie = torch.ones((1, 1, 4, 256), device=dev, dtype=_BF16)
    k_sc = torch.ones((1, k_blocks), device=dev, dtype=_FP32)

    k_zero = torch.full((1, k_blocks, 256), -127, device=dev, dtype=_I8)
    k_zero[0, [17, 1024, k_blocks - 9]] = 127
    k_exact = torch.full((1, k_blocks, 256), -127, device=dev, dtype=_I8)
    step = k_blocks // (top_k + 4)
    k_exact[0, torch.arange(3, 3 + top_k * step, step, device=dev)] = 127
    k_mass = torch.full((1, k_blocks, 256), 40, device=dev, dtype=_I8)
    k_mass[0, [5, 700, k_blocks - 11]] = 120

    for k_case in (k_zero, k_exact, k_mass):
        _assert_topk_matches_ref(
            q_tie, k_case, top_k, q_ref=q_tie.float(), is_causal=False, scale=1.0, key_scales=k_sc
        )

    gen = torch.Generator(device=dev).manual_seed(9505 + k_blocks)
    _assert_topk_cudagraph_replay(
        torch.randn((1, 1, 4, 256), device=dev, dtype=_BF16, generator=gen),
        torch.randint(-127, 128, (1, k_blocks, 256), device=dev, dtype=_I8, generator=gen),
        top_k,
        steps=4,
        gen=gen,
        block_tokens=4,
        is_causal=True,
        query_offset=k_blocks * 4 - 1,
        key_scales=torch.rand((1, k_blocks), device=dev, dtype=_FP32, generator=gen) + 0.01,
    )


@pytest.mark.gpu
@_REQUIRE_GPU
def test_sparse_indexer_topk_preserves_counts_at_26bit_boundary() -> None:
    """Verify radix histogram selection preserves full int32 counts at K_blocks = 2**26."""
    dev = torch.device("cuda:0")
    k_blocks, top_k = 1 << 26, 512
    q = torch.ones((1, 1, 1, 1), dtype=_BF16, device=dev)
    k = torch.ones((1, k_blocks, 1), dtype=_I8, device=dev)
    k_sc = torch.ones((1, k_blocks), dtype=_FP32, device=dev)

    with torch.inference_mode():
        ids, cnt = sparse_indexer_topk(q, k, top_k, is_causal=False, scale=1.0, key_scales=k_sc)
        assert int(cnt.item()) == top_k
        assert torch.equal(
            ids, torch.arange(top_k, dtype=torch.int32, device=dev).view(1, 1, top_k)
        )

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
    _assert_int8_exact_topk(
        dev,
        gen,
        (1, 1, 64, 128, k_blocks, top_k, 1),
        use_w=True,
        positive_w=True,
        q_off=k_blocks - 1,
        return_open_tail=False,
    )
    _assert_topk_cudagraph_replay(
        torch.randn((1, 1, 64, 128), device=dev, dtype=_BF16, generator=gen),
        torch.randint(-64, 65, (1, k_blocks, 128), device=dev, generator=gen).to(_I8),
        top_k,
        steps=3,
        gen=gen,
        head_weights=torch.rand((1, 1, 64), device=dev, dtype=_FP32, generator=gen) + 0.1,
        block_tokens=1,
        is_causal=True,
        query_offset=k_blocks - 1,
        key_scales=torch.ones((1, k_blocks), device=dev, dtype=_FP32),
    )


# ---------------------------------------------------------------------------
# Live GPU key compression, MTP rollback, AoS slabs, and Norm.rms/layer tests
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@_REQUIRE_GPU
@pytest.mark.parametrize(
    ("d_idx", "rope_dim", "block_tokens", "norm_weight_offset", "use_norm", "dtype"),
    [
        pytest.param(128, 128, 4, 1.0, True, _BF16, id="qwen4-full-rope-bf16"),
        pytest.param(256, 64, 4, 1.0, True, _BF16, id="qwen4-partial-rope-d256-bf16"),
        pytest.param(128, 96, 4, 0.0, True, _FP32, id="std-norm-partial-rope-fp32"),
        pytest.param(256, None, 4, 1.0, False, _FP16, id="mean-only-no-rope-fp16"),
        pytest.param(128, 64, 1, 1.0, True, _BF16, id="kgroup1-dsa-bf16"),
        pytest.param(128, 64, 8, 1.0, True, _FP32, id="kgroup8-fp32"),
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
    expected_blocks, expected_tail = total_tokens // block_tokens, total_tokens % block_tokens
    max_blocks = expected_blocks + 4

    raw = torch.randn((batch, total_tokens, d_idx), device=dev, dtype=dtype, generator=gen)
    cos, sin = _rand_rope(batch, total_tokens, rope_dim, dtype=dtype, device=dev, gen=gen)
    norm = (
        Norm.rms(
            torch.randn((d_idx,), device=dev, dtype=dtype, generator=gen) * 0.1,
            weight_offset=norm_weight_offset,
        )
        if use_norm
        else None
    )

    cache_ref = _alloc_cache(
        batch,
        max_blocks,
        d_idx,
        block_tokens=block_tokens,
        rope_dim=rope_dim,
        dtype=dtype,
        device=dev,
    )
    cache_full = _alloc_cache(
        batch,
        max_blocks,
        d_idx,
        block_tokens=block_tokens,
        rope_dim=rope_dim,
        dtype=dtype,
        device=dev,
    )
    cache_inc = _alloc_cache(
        batch,
        max_blocks,
        d_idx,
        block_tokens=block_tokens,
        ring=16,
        rope_dim=rope_dim,
        dtype=dtype,
        device=dev,
    )

    with torch.inference_mode():
        nb_full = _update_and_check_ref(raw, cache_full, cache_ref, cos=cos, sin=sin, norm=norm)
        _run_chunked_updates(
            raw, cache_inc, (3, 7, 1, 1, 1, 1, 5, 1, 2, 13), cos=cos, sin=sin, norm=norm
        )
    assert torch.equal(
        nb_full, torch.full((batch,), expected_blocks, dtype=torch.int32, device=dev)
    )
    _assert_cache_close(cache_full, cache_ref, expected_blocks, raw_dtype=dtype)
    _assert_cache_close(
        cache_inc, cache_full, expected_blocks, float_tol=1e-6 if dtype is _FP32 else 1e-3
    )

    if block_tokens > 1 and expected_tail > 0:
        assert cache_inc.tail_keys is not None
        assert cache_full.tail_keys is not None
        gs = expected_blocks * block_tokens
        inc_s = [(gs + i) % cache_inc.tail_ring_size for i in range(expected_tail)]
        full_s = [(gs + i) % cache_full.tail_ring_size for i in range(expected_tail)]
        assert torch.equal(cache_inc.tail_keys[:, inc_s], cache_full.tail_keys[:, full_s])
        if rope_dim is not None:
            assert cache_inc.tail_cos is not None
            assert cache_full.tail_cos is not None
            assert cache_inc.tail_sin is not None
            assert cache_full.tail_sin is not None
            inc_r = expected_blocks % (cache_inc.tail_ring_size // block_tokens)
            full_r = expected_blocks % (cache_full.tail_ring_size // block_tokens)
            assert torch.equal(cache_inc.tail_cos[:, inc_r], cache_full.tail_cos[:, full_r])
            assert torch.equal(cache_inc.tail_sin[:, inc_r], cache_full.tail_sin[:, full_r])


def _snapshot_committed(
    cache: SparseIndexerKeyCache, pos: torch.Tensor
) -> list[tuple[int, torch.Tensor, list[int], int, torch.Tensor, torch.Tensor, torch.Tensor]]:
    assert cache.tail_keys is not None
    assert cache.tail_cos is not None
    assert cache.tail_sin is not None
    bt, ring = cache.block_tokens, cache.tail_ring_size
    snaps = []
    for b in range(cache.batch_size):
        p_b = int(pos[b].item())
        ob, ot = p_b // bt, p_b % bt
        r_slots = [(ob * bt + i) % ring for i in range(ot)]
        r_rope = ob % (ring // bt)
        snaps.append(
            (
                ob,
                cache.pooled_keys[b, :ob].clone(),
                r_slots,
                r_rope,
                cache.tail_keys[b, r_slots].clone(),
                cache.tail_cos[b, r_rope].clone(),
                cache.tail_sin[b, r_rope].clone(),
            )
        )
    return snaps


def _assert_committed_untouched(
    cache: SparseIndexerKeyCache,
    snaps: list[tuple[int, torch.Tensor, list[int], int, torch.Tensor, torch.Tensor, torch.Tensor]],
) -> None:
    assert cache.tail_keys is not None
    assert cache.tail_cos is not None
    assert cache.tail_sin is not None
    for b, (ob, blk_s, r_slots, r_rope, tk_s, tc_s, ts_s) in enumerate(snaps):
        assert torch.equal(cache.pooled_keys[b, :ob], blk_s)
        if r_slots:
            assert torch.equal(cache.tail_keys[b, r_slots], tk_s)
            assert torch.equal(cache.tail_cos[b, r_rope], tc_s)
            assert torch.equal(cache.tail_sin[b, r_rope], ts_s)


@pytest.mark.gpu
@_REQUIRE_GPU
def test_key_compression_mtp_verify_rollback_and_end_to_end_qsa() -> None:
    """Verify ring-buffer zero-rollback MTP verify across multi-round variable acceptance."""
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev).manual_seed(2026)
    batch, d_idx, rope_dim, block_tokens, prefill_len = 3, 256, 128, 4, 13
    raw_pre = torch.randn((batch, prefill_len, d_idx), device=dev, dtype=_BF16, generator=gen)
    cos_pre, sin_pre = _rand_rope(1, prefill_len, rope_dim, dtype=_BF16, device=dev, gen=gen)
    assert cos_pre is not None
    assert sin_pre is not None
    norm = Norm.rms(torch.randn((d_idx,), device=dev, dtype=_BF16, generator=gen) * 0.1)
    cache = _alloc_cache(batch, 32, d_idx, block_tokens=block_tokens, rope_dim=rope_dim, device=dev)

    with torch.inference_mode():
        nb_pre = update_sparse_indexer_keys_(
            raw_pre, cache, start_pos=0, cos=cos_pre, sin=sin_pre, norm=norm
        )
    assert torch.equal(nb_pre, torch.tensor([3, 3, 3], dtype=torch.int32, device=dev))

    pos = torch.full((batch,), prefill_len, dtype=torch.int32, device=dev)
    accepted_k = [raw_pre[b : b + 1] for b in range(batch)]
    accepted_c, accepted_s = [cos_pre] * batch, [sin_pre] * batch
    rounds = ((6, (0, 2, 5)), (4, (4, 1, 3)), (9, (7, 0, 9)), (6, (3, 6, 2)), (1, (1, 1, 1)))

    with torch.inference_mode():
        for round_idx, (seq_len, acc_counts) in enumerate(rounds):
            snaps = _snapshot_committed(cache, pos)
            raw_step = torch.randn((batch, seq_len, d_idx), device=dev, dtype=_BF16, generator=gen)
            cos_step, sin_step = _rand_rope(1, seq_len, rope_dim, dtype=_BF16, device=dev, gen=gen)
            assert cos_step is not None
            assert sin_step is not None
            nb_step = update_sparse_indexer_keys_(
                raw_step, cache, start_pos=pos, cos=cos_step, sin=sin_step, norm=norm
            )
            assert torch.equal(nb_step, (pos + seq_len) // block_tokens)
            _assert_committed_untouched(cache, snaps)

            if round_idx == 0:
                q_v = torch.randn(
                    (batch, seq_len, 4, d_idx), device=dev, dtype=_BF16, generator=gen
                )
                ids_v, cnt_v, ts_v, tl_v = sparse_indexer_topk(
                    q_v,
                    cache.pooled_keys,
                    top_k=3,
                    block_tokens=block_tokens,
                    is_causal=True,
                    query_offset=pos,
                    num_key_blocks=nb_step,
                    return_open_tail=True,
                )
                assert torch.equal(
                    tl_v, torch.tensor([[2, 3, 0, 1, 2, 3]] * batch, dtype=torch.int32, device=dev)
                )
                assert torch.equal(
                    cnt_v, torch.full((batch, seq_len), 3, dtype=torch.int32, device=dev)
                )
                assert (ids_v.shape, ts_v.shape) == ((batch, seq_len, 3), (batch, seq_len))

            for b, acc in enumerate(acc_counts):
                if acc > 0:
                    accepted_k[b] = torch.cat((accepted_k[b], raw_step[b : b + 1, :acc]), dim=1)
                    accepted_c[b] = torch.cat((accepted_c[b], cos_step[:, :acc]), dim=1)
                    accepted_s[b] = torch.cat((accepted_s[b], sin_step[:, :acc]), dim=1)
            pos = pos + torch.tensor(acc_counts, dtype=torch.int32, device=dev)

    for b in range(batch):
        nb_b = int(pos[b].item()) // block_tokens
        ref_c = _alloc_cache(
            1, max(nb_b, 1), d_idx, block_tokens=block_tokens, rope_dim=rope_dim, device=dev
        )
        update_sparse_indexer_keys_reference_(
            accepted_k[b], ref_c, cos=accepted_c[b], sin=accepted_s[b], norm=norm
        )
        _assert_cache_close(cache.slice(b, b + 1), ref_c, nb_b)


@pytest.mark.gpu
@_REQUIRE_GPU
def test_key_compression_strided_start_pos_and_overflow_guard() -> None:
    """Verify strided read-only start_pos, negative clamp, and max_blocks capacity guard."""
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev).manual_seed(2027)
    strided_pos = torch.tensor([[4, 99], [8, 99], [-5, 99]], dtype=torch.int32, device=dev)[:, 0]
    assert not strided_pos.is_contiguous()
    c_strided = _alloc_cache(3, 16, 64, block_tokens=1, device=dev)
    rk_s = torch.randn((3, 3, 64), device=dev, dtype=_BF16, generator=gen)
    with torch.inference_mode():
        nb_strided = update_sparse_indexer_keys_(rk_s, c_strided, start_pos=strided_pos)
        eff = update_sparse_indexer_keys_(
            torch.randn((1, 20, 64), device=dev, dtype=_BF16),
            _alloc_cache(1, 2, 64, block_tokens=4, device=dev),
            start_pos=0,
        )
    assert torch.equal(nb_strided, torch.tensor([7, 11, 3], dtype=torch.int32, device=dev))
    assert torch.equal(eff, torch.tensor([2], dtype=torch.int32, device=dev))
    for b, s0 in ((0, 4), (1, 8), (2, 0)):
        assert torch.equal(c_strided.pooled_keys[b, s0 : s0 + 3], rk_s[b])


@pytest.mark.gpu
@_REQUIRE_GPU
@pytest.mark.parametrize(
    ("block_tokens", "rope_dim", "tail_dtype"),
    [
        pytest.param(4, 256, _BF16, id="int8-qwen4-full-rope-bf16"),
        pytest.param(4, 64, _FP16, id="int8-qwen4-partial-rope-fp16"),
        pytest.param(1, None, _FP32, id="int8-dsa-no-rope-fp32"),
    ],
)
def test_int8_key_compression_parity_and_mtp_rollback(
    block_tokens: int, rope_dim: int | None, tail_dtype: torch.dtype
) -> None:
    """Verify fused INT8 update_sparse_indexer_keys_ matches reference across prefill/decode/MTP."""
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev).manual_seed(4242 + block_tokens + (rope_dim or 0))
    batch, seq_len, d_idx, max_blocks = 2, 35, 256, 24

    raw = torch.randn((batch, seq_len, d_idx), device=dev, dtype=tail_dtype, generator=gen)
    raw[0, 4:8] = 0.0  # Exercise exact all-zero block quantization (scale == 0.0)
    cos, sin = _rand_rope(batch, seq_len, rope_dim, dtype=tail_dtype, device=dev, gen=gen)
    norm = Norm.rms(torch.randn((d_idx,), device=dev, dtype=tail_dtype, generator=gen))
    ckw: dict[str, Any] = {
        "block_tokens": block_tokens,
        "rope_dim": rope_dim,
        "dtype": _I8,
        "tail_dtype": tail_dtype,
        "device": dev,
    }
    c_gpu, c_ref, c_inc = (
        _alloc_cache(batch, max_blocks, d_idx, **ckw),
        _alloc_cache(batch, max_blocks, d_idx, **ckw),
        _alloc_cache(batch, max_blocks, d_idx, **ckw),
    )
    with torch.inference_mode():
        nb_gpu = _update_and_check_ref(raw, c_gpu, c_ref, cos=cos, sin=sin, norm=norm)
        _run_chunked_updates(raw, c_inc, (1,) * seq_len, cos=cos, sin=sin, norm=norm)
    n_blk = int(nb_gpu[0].item())
    _assert_cache_close(c_gpu, c_ref, n_blk, int8_mode="diff1", scale_atol=1e-5)
    _assert_cache_close(c_inc, c_gpu, n_blk, int8_mode="exact", scale_atol=1e-5)

    spec_raw = torch.randn((batch, 4, d_idx), device=dev, dtype=tail_dtype, generator=gen)
    spec_cos, spec_sin = _rand_rope(batch, 4, rope_dim, dtype=tail_dtype, device=dev, gen=gen)
    pos = torch.full((batch,), seq_len, dtype=torch.int32, device=dev)
    assert c_inc.key_scales is not None
    saved_k, saved_s = c_inc.pooled_keys[:, :n_blk].clone(), c_inc.key_scales[:, :n_blk].clone()
    with torch.inference_mode():
        nb_spec = update_sparse_indexer_keys_(
            spec_raw, c_inc, start_pos=pos, cos=spec_cos, sin=spec_sin, norm=norm
        )
        assert torch.equal(c_inc.pooled_keys[:, :n_blk], saved_k)
        assert torch.equal(c_inc.key_scales[:, :n_blk], saved_s)

        q_spec = torch.randn((batch, 4, 4, d_idx), device=dev, dtype=tail_dtype, generator=gen)
        ids_s, cnt_s = sparse_indexer_topk(
            q_spec,
            c_inc.pooled_keys,
            4,
            block_tokens=block_tokens,
            is_causal=True,
            query_offset=pos,
            num_key_blocks=nb_spec,
            key_scales=c_inc.key_scales,
        )
        assert ids_s.shape == (batch, 4, 4)
        assert (cnt_s >= 1).all()

        pos = pos + torch.tensor([2, 1], dtype=torch.int32, device=dev)
        next_raw = torch.randn((batch, 5, d_idx), device=dev, dtype=tail_dtype, generator=gen)
        next_cos, next_sin = _rand_rope(batch, 5, rope_dim, dtype=tail_dtype, device=dev, gen=gen)
        nb_next = update_sparse_indexer_keys_(
            next_raw, c_inc, start_pos=pos, cos=next_cos, sin=next_sin, norm=norm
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
        ref_c = _alloc_cache(1, max_blocks, d_idx, **ckw)
        cnt = int(
            update_sparse_indexer_keys_reference_(
                full_k, ref_c, start_pos=0, cos=full_c, sin=full_s, norm=norm
            ).item()
        )
        assert cnt == int(nb_next[b].item())
        _assert_cache_close(c_inc.slice(b, b + 1), ref_c, cnt, int8_mode="diff1", scale_atol=1e-5)


@pytest.mark.gpu
@_REQUIRE_GPU
def test_update_sparse_indexer_keys_launch_counts() -> None:
    """Verify single-launch dispatch across decode, MTP, and prefill for block_tokens >= 1."""
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev).manual_seed(9701)

    for bt, d_idx, rope_dim, seq_lens in (
        (4, 256, 64, (0, 1, 4, 5, 6, 9, 16, 17, 32, 256)),
        (1, 128, 128, (0, 1, 6, 16, 32)),
    ):
        norm = Norm.rms(torch.randn((d_idx,), device=dev, dtype=_BF16, generator=gen) * 0.1)
        start_pos = torch.tensor([13, 15], dtype=torch.int32, device=dev)
        for seq_len in seq_lens:
            cache = _alloc_cache(
                2, 128, d_idx, block_tokens=bt, rope_dim=rope_dim, dtype=_I8, device=dev
            )
            raw = torch.randn((2, seq_len, d_idx), device=dev, dtype=_BF16, generator=gen)
            cos, sin = _rand_rope(1, seq_len, rope_dim, dtype=_BF16, device=dev, gen=gen)
            with torch.inference_mode():
                update_sparse_indexer_keys_(
                    raw,
                    _clone_sparse_cache(cache),
                    start_pos=start_pos,
                    cos=cos,
                    sin=sin,
                    norm=norm,
                )
                with capture_triton_launches() as launched:
                    update_sparse_indexer_keys_(
                        raw, cache, start_pos=start_pos, cos=cos, sin=sin, norm=norm
                    )
            assert launched == ["sparse_indexer_compress_keys_kernel"], (
                f"bt={bt} S={seq_len}: {launched}"
            )


@pytest.mark.gpu
@_REQUIRE_GPU
def test_update_sparse_indexer_keys_mtp_reference_parity() -> None:
    """Verify exact reference parity across tail offsets, ring sizes, and S=0..18."""
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev).manual_seed(9702)

    for cache_dtype in (_BF16, _I8):
        for bt, ring, d_idx, rope_dim, pre_lens in (
            (4, 16, 256, 64, (12, 13, 14, 15)),
            (4, 4, 96, 48, (12, 13, 14, 15)),
            (1, None, 128, 128, (5, 8)),
        ):
            batch = len(pre_lens)
            norm = Norm.rms(torch.randn((d_idx,), device=dev, dtype=_BF16, generator=gen) * 0.1)
            base_cache = _alloc_cache(
                batch,
                32,
                d_idx,
                block_tokens=bt,
                ring=ring,
                rope_dim=rope_dim,
                dtype=cache_dtype,
                device=dev,
            )
            for t in (base_cache.tail_keys, base_cache.tail_cos, base_cache.tail_sin):
                if t is not None:
                    t.zero_()
            with torch.inference_mode():
                for b, pre_len in enumerate(pre_lens):
                    pre_c, pre_s = _rand_rope(
                        1, pre_len, rope_dim, dtype=_BF16, device=dev, gen=gen
                    )
                    update_sparse_indexer_keys_(
                        torch.randn((1, pre_len, d_idx), device=dev, dtype=_BF16, generator=gen),
                        base_cache.slice(b, b + 1),
                        start_pos=0,
                        cos=pre_c,
                        sin=pre_s,
                        norm=norm,
                    )
            start_pos = torch.tensor(pre_lens, dtype=torch.int32, device=dev)

            for seq_len in (0, 1, 5, 6, 9, 13, 18):
                raw = torch.randn((batch, seq_len, d_idx), device=dev, dtype=_BF16, generator=gen)
                cos, sin = _rand_rope(batch, seq_len, rope_dim, dtype=_BF16, device=dev, gen=gen)
                c_gpu, c_ref = _clone_sparse_cache(base_cache), _clone_sparse_cache(base_cache)
                with torch.inference_mode():
                    nb_ref = _update_and_check_ref(
                        raw, c_gpu, c_ref, start_pos=start_pos, cos=cos, sin=sin, norm=norm
                    )
                _assert_cache_close(c_gpu, c_ref, nb_ref, check_tail=True)


@pytest.mark.gpu
@_REQUIRE_GPU
@pytest.mark.parametrize("cache_dtype", [_BF16, _I8], ids=["bf16", "int8"])
def test_sparse_indexer_packed_aos_slab_and_slice_gpu_parity(cache_dtype: torch.dtype) -> None:
    """Verify PageCache-style interleaved AoS slabs, slice(), and ring updates on GPU."""
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev).manual_seed(9801 if cache_dtype is _BF16 else 9802)
    slab, cache, ref_cache, norm = _make_aos_pair(cache_dtype, dev, gen)
    slot3_before = slab[3].clone()
    pos = torch.zeros((4,), dtype=torch.int32, device=dev)

    with torch.inference_mode():
        for slot, seq_len in ((0, 17), (1, 11), (2, 19)):
            rk = torch.randn((1, seq_len, 128), device=dev, dtype=_BF16, generator=gen)
            cos, sin = _rand_rope(1, seq_len, 64, dtype=_BF16, device=dev, gen=gen)
            _update_and_check_ref(
                rk,
                cache.slice(slot, slot + 1),
                ref_cache.slice(slot, slot + 1),
                cos=cos,
                sin=sin,
                norm=norm,
                check_launch=True,
            )
            pos[slot] = seq_len
        assert torch.equal(slab[3], slot3_before)

        sub_gpu, sub_ref = cache.slice(0, 3), ref_cache.slice(0, 3)
        for seq_len in (1, 4, 9, 17):
            rk = torch.randn((3, seq_len, 128), device=dev, dtype=_BF16, generator=gen)
            cos, sin = _rand_rope(3, seq_len, 64, dtype=_BF16, device=dev, gen=gen)
            _update_and_check_ref(
                rk,
                sub_gpu,
                sub_ref,
                start_pos=pos[:3],
                cos=cos,
                sin=sin,
                norm=norm,
                check_launch=True,
            )
            pos[:3] += seq_len
        assert torch.equal(slab[3], slot3_before)

        num_blks = pos[:3] // 4
        _assert_cache_close(
            sub_gpu, sub_ref, num_blks, int8_mode="exact", scale_atol=1e-5, float_tol=1e-2
        )
        q = torch.randn((3, 2, 4, 128), device=dev, dtype=_BF16, generator=gen)
        q_off = (pos[:3] - 2).contiguous()
        ids_g, cnt_g = sparse_indexer_topk(
            q,
            sub_gpu.pooled_keys,
            top_k=4,
            block_tokens=4,
            is_causal=True,
            query_offset=q_off,
            num_key_blocks=num_blks,
            key_scales=sub_gpu.key_scales,
        )
        ids_r, cnt_r = sparse_indexer_topk_reference(
            q,
            sub_ref.pooled_keys,
            top_k=4,
            block_tokens=4,
            is_causal=True,
            query_offset=q_off,
            num_key_blocks=num_blks,
            key_scales=sub_ref.key_scales,
        )
        assert torch.equal(cnt_g, cnt_r)
        if cache_dtype is _I8:
            assert ids_g.shape == ids_r.shape
        else:
            _assert_topk_close(ids_g, cnt_g, ids_r, cnt_r, query=q, key=sub_ref.pooled_keys)


@pytest.mark.gpu
@_REQUIRE_GPU
def test_sparse_indexer_weightless_norm_rms_and_norm_rejections() -> None:
    """Verify weightless ``Norm.rms()`` compression parity and non-mutating Norm rejections."""
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev).manual_seed(9845)
    c_act = _alloc_cache(2, 16, 128, block_tokens=4, rope_dim=64, device=dev, guard_val=13.5)
    c_ref = _clone_sparse_cache(c_act)
    rk = torch.randn((2, 12, 128), device=dev, dtype=_BF16, generator=gen)
    cos, sin = _rand_rope(2, 12, 64, dtype=_BF16, device=dev, gen=gen)
    pos = torch.zeros((2,), dtype=torch.int32, device=dev)

    pooled_before = c_act.pooled_keys.clone()
    with pytest.raises(ValueError, match="does not support gated Norm"):
        update_sparse_indexer_keys_(
            rk, c_act, start_pos=pos, cos=cos, sin=sin, norm=Norm.rms().gated(rk)
        )
    assert torch.equal(c_act.pooled_keys, pooled_before)

    with torch.inference_mode():
        _update_and_check_ref(
            rk,
            c_act,
            c_ref,
            start_pos=pos,
            cos=cos,
            sin=sin,
            norm=Norm.rms(eps=1e-5),
            check_launch=True,
        )
    _assert_cache_close(c_act, c_ref, 3)


_LN_CASES = [
    pytest.param((128, 64, 1, True, True, 0.0, _BF16, _BF16, _BF16), id="dsa-bt1-d128-rope64-bf16"),
    pytest.param(
        (128, None, 1, True, True, 0.0, _BF16, _I8, _FP32), id="dsa-bt1-d128-int8-fp32params"
    ),
    pytest.param(
        (256, 128, 4, True, True, 0.0, _BF16, _BF16, _BF16), id="pooled-bt4-d256-rope128-bf16"
    ),
    pytest.param(
        (96, 64, 4, True, True, 1.0, _FP32, _FP32, _FP32), id="nonpow2-d96-bt4-offset1-fp32"
    ),
    pytest.param(
        (192, None, 1, False, False, 0.0, _FP32, _FP32, _FP32),
        id="nonpow2-d192-bt1-affine-free-fp32",
    ),
    pytest.param(
        (96, None, 1, True, False, 0.0, _FP16, _FP16, _FP16), id="nonpow2-d96-weight-only-fp16"
    ),
    pytest.param((96, 32, 4, False, True, 0.0, _FP32, _I8, _FP32), id="nonpow2-d96-bias-only-int8"),
    pytest.param((1, None, 1, True, True, 0.0, _FP32, _FP32, _FP32), id="edge-d1-bt1-fp32"),
]


@pytest.mark.gpu
@_REQUIRE_GPU
@pytest.mark.parametrize("spec", _LN_CASES)
def test_key_compression_layer_norm_parity_and_chunking(
    spec: tuple[int, int | None, int, bool, bool, float, torch.dtype, torch.dtype, torch.dtype],
) -> None:
    """Verify LayerNorm parity against ``F.layer_norm`` and reference across dtypes & chunking."""
    d_idx, rope_dim, block_tokens, use_w, use_b, offset, dtype, cache_dtype, param_dtype = spec
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev).manual_seed(401 + d_idx + block_tokens)
    batch, total_tokens = 2, 29
    expected_blocks = total_tokens // block_tokens
    max_blocks = expected_blocks + 5

    raw = torch.randn((batch, total_tokens, d_idx), device=dev, dtype=dtype, generator=gen) + 5.0
    cos, sin = _rand_rope(batch, total_tokens, rope_dim, dtype=dtype, device=dev, gen=gen)
    norm_w = (
        torch.randn((d_idx,), device=dev, dtype=param_dtype, generator=gen) * 0.25 + 1.0
        if use_w
        else None
    )
    norm_b = (
        torch.randn((d_idx,), device=dev, dtype=param_dtype, generator=gen) * 0.5 if use_b else None
    )
    layer_norm = Norm.layer(norm_w, norm_b, eps=1e-5, weight_offset=offset)

    guard_val = 42 if cache_dtype is _I8 else 13.5
    ckw: dict[str, Any] = {
        "block_tokens": block_tokens,
        "rope_dim": rope_dim,
        "dtype": cache_dtype,
        "tail_dtype": dtype,
        "device": dev,
        "guard_val": guard_val,
    }
    ref_cache = _alloc_cache(batch, max_blocks, d_idx, **ckw)
    gpu_cache = _alloc_cache(batch, max_blocks, d_idx, **ckw)
    inc_cache = _alloc_cache(batch, max_blocks, d_idx, **ckw)
    with torch.inference_mode():
        _update_and_check_ref(
            raw, gpu_cache, ref_cache, cos=cos, sin=sin, norm=layer_norm, check_launch=True
        )
    assert torch.equal(
        gpu_cache.pooled_keys[:, expected_blocks:],
        torch.full_like(gpu_cache.pooled_keys[:, expected_blocks:], guard_val),
    )
    if gpu_cache.key_scales is not None:
        assert torch.equal(
            gpu_cache.key_scales[:, expected_blocks:],
            torch.full_like(gpu_cache.key_scales[:, expected_blocks:], 7.25),
        )
    _assert_cache_close(gpu_cache, ref_cache, expected_blocks, raw_dtype=dtype, int8_mode="dequant")

    # Cross-check directly against torch.nn.functional.layer_norm when RoPE is disabled.
    if rope_dim is None and cache_dtype is not _I8:
        pooled_f32 = (
            raw[:, : expected_blocks * block_tokens]
            .reshape(batch, expected_blocks, block_tokens, d_idx)
            .float()
            .mean(dim=2)
        )
        ln_oracle = torch.nn.functional.layer_norm(
            pooled_f32,
            (d_idx,),
            weight=None if norm_w is None else (offset + norm_w.float()),
            bias=None if norm_b is None else norm_b.float(),
            eps=1e-5,
        ).to(dtype)
        tol = 1e-5 if dtype is _FP32 else 2e-2
        torch.testing.assert_close(
            gpu_cache.pooled_keys[:, :expected_blocks], ln_oracle, atol=tol, rtol=tol
        )
        if not use_w and not use_b and d_idx > 1:
            assert (
                gpu_cache.pooled_keys[:, :expected_blocks].float().mean(dim=-1).abs().max() < 1e-5
            )

    with torch.inference_mode():
        _run_chunked_updates(
            raw, inc_cache, (3, 1, 5, 2, 7, 1, 10), cos=cos, sin=sin, norm=layer_norm
        )
    _assert_cache_close(
        inc_cache,
        gpu_cache,
        expected_blocks,
        raw_dtype=dtype,
        int8_mode="exact",
        scale_atol=1e-6,
        scale_rtol=1e-6,
    )


# ---------------------------------------------------------------------------
# Live GPU opcheck, torch.compile, CUDA Graphs, and multi-GPU tests
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@_REQUIRE_GPU
@pytest.mark.parametrize("key_dtype", [_BF16, _I8], ids=["bf16", "int8"])
def test_sparse_indexer_opcheck(key_dtype: torch.dtype) -> None:
    dev = torch.device("cuda:0")
    q = torch.randn((2, 5, 4, 128), device=dev, dtype=_BF16)
    k = (
        torch.randint(-127, 128, (2, 40, 128), device=dev, dtype=_I8)
        if key_dtype is _I8
        else torch.randn((2, 40, 128), device=dev, dtype=_BF16)
    )
    args: tuple[Any, ...] = (
        q,
        k,
        8,
        torch.randn((2, 5, 4), device=dev, dtype=_FP32),
        4,
        None,
        True,
        32,
        -1,
        torch.tensor([10, 80], dtype=torch.int32, device=dev),
        0,
        torch.tensor([12, 36], dtype=torch.int32, device=dev),
        True,
    )
    if key_dtype is _I8:
        args = (*args, torch.rand((2, 40), device=dev, dtype=_FP32) + 0.01)
    with torch.inference_mode():
        torch.library.opcheck(
            torch.ops.piper_kernels.sparse_indexer_topk.default, args, test_utils=_OPCHECK_UTILS
        )


@pytest.mark.gpu
@_REQUIRE_GPU
@pytest.mark.parametrize("key_dtype", [_BF16, _I8], ids=["bf16", "int8"])
def test_sparse_indexer_topk_torch_compile(key_dtype: torch.dtype) -> None:
    """Verify 1-frame dynamic compile & captured custom_op for float and INT8 topk."""
    dev = torch.device("cuda:0")
    captured_ops: list[str] = []

    def _inspect(gm: torch.fx.GraphModule, example_inputs: list[object]) -> torch.fx.GraphModule:
        captured_ops.extend(str(n.target) for n in gm.graph.nodes if n.op == "call_function")
        return gm

    counter = CompileCounterWithBackend(_inspect if key_dtype is _BF16 else "eager")
    k = (
        torch.randint(-127, 128, (1, 128, 128), device=dev, dtype=_I8)
        if key_dtype is _I8
        else torch.randn((1, 128, 128), device=dev, dtype=_BF16)
    )
    ks = torch.rand((1, 128), device=dev, dtype=_FP32) + 0.01 if key_dtype is _I8 else None
    q_off = torch.tensor([300], dtype=torch.int32, device=dev)
    nkb = torch.tensor([100], dtype=torch.int32, device=dev)

    fn = torch.compile(
        lambda q_, k_, ks_, qo_, nb_: sparse_indexer_topk(
            q_,
            k_,
            16,
            block_tokens=4,
            is_causal=True,
            query_offset=qo_,
            num_key_blocks=nb_,
            return_open_tail=True,
            key_scales=ks_,
        ),
        fullgraph=True,
        dynamic=True,
        backend=counter,
    )
    with torch.inference_mode():
        for seq_q in (4, 7):
            qi = torch.randn((1, seq_q, 4, 128), device=dev, dtype=_BF16)
            torch._dynamo.mark_dynamic(qi, 1)
            out_c = fn(qi, k, ks, q_off, nkb)
            ref_e = sparse_indexer_topk(
                qi,
                k,
                16,
                block_tokens=4,
                is_causal=True,
                query_offset=q_off,
                num_key_blocks=nkb,
                return_open_tail=True,
                key_scales=ks,
            )
            for a, b in zip(out_c, ref_e, strict=True):
                assert torch.equal(a, b)
    assert counter.frame_count == 1
    if key_dtype is _BF16:
        assert any("sparse_indexer_topk" in op for op in captured_ops)


@pytest.mark.gpu
@_REQUIRE_GPU
@pytest.mark.parametrize(
    ("norm_kind", "block_tokens", "cache_dtype", "use_tensor_pos", "backend"),
    [
        pytest.param("rms", 4, _BF16, True, "inductor", id="rms-bf16-tensor-pos"),
        pytest.param("rms", 4, _I8, False, "inductor", id="rms-int8-scalar-pos"),
        pytest.param("rms", 4, _I8, True, "inductor", id="rms-int8-tensor-pos"),
        pytest.param("layer", 1, _BF16, True, "inductor", id="layer-bt1-bf16"),
        pytest.param("layer", 1, _I8, True, "eager", id="layer-bt1-int8"),
        pytest.param("layer", 4, _BF16, True, "eager", id="layer-bt4-bf16"),
        pytest.param("layer", 4, _I8, True, "inductor", id="layer-bt4-int8"),
    ],
)
def test_update_sparse_indexer_keys_dynamic_compile(
    norm_kind: Literal["rms", "layer"],
    block_tokens: int,
    cache_dtype: torch.dtype,
    use_tensor_pos: bool,
    backend: str,
) -> None:
    """Verify 1-launch fullgraph=True, dynamic=True compile for RMSNorm and LayerNorm updates."""
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev).manual_seed(
        9703 if norm_kind == "rms" else 601 + block_tokens
    )
    batch = 1 if norm_kind == "rms" else 2
    d_idx = 256 if (norm_kind == "rms" and cache_dtype is _I8) else 128
    norm = (
        Norm.rms(torch.randn((d_idx,), device=dev, dtype=_BF16, generator=gen) * 0.1)
        if norm_kind == "rms"
        else Norm.layer(
            torch.randn((d_idx,), device=dev, dtype=_FP32, generator=gen) * 0.2 + 1.0,
            torch.randn((d_idx,), device=dev, dtype=_FP32, generator=gen) * 0.3,
            eps=1e-5,
        )
    )
    cache_c = _alloc_cache(
        batch, 64, d_idx, block_tokens=block_tokens, rope_dim=64, dtype=cache_dtype, device=dev
    )
    for t in (cache_c.tail_keys, cache_c.tail_cos, cache_c.tail_sin):
        if t is not None:
            t.zero_()
    cache_ref = _clone_sparse_cache(cache_c)
    counter = CompileCounterWithBackend(backend)
    fn = torch.compile(
        lambda rk, c, s, sp: update_sparse_indexer_keys_(
            rk, cache_c, start_pos=sp, cos=c, sin=s, norm=norm
        ),
        fullgraph=True,
        dynamic=True,
        backend=counter,
    )
    frames_after_first: int | None = None
    cur_pos = 0
    steps = (5, 3, 6, 9, 20) if norm_kind == "rms" else (3, 5, 2)
    with torch.inference_mode():
        for seq_len in steps:
            rk = torch.randn((batch, seq_len, d_idx), device=dev, dtype=_BF16, generator=gen)
            c, s = _rand_rope(batch, seq_len, 64, dtype=_BF16, device=dev, gen=gen)
            assert c is not None
            assert s is not None
            for t in (rk, c, s):
                torch._dynamo.mark_dynamic(t, 1)
            sp_arg: int | torch.Tensor = (
                torch.full((batch,), cur_pos, dtype=torch.int32, device=dev)
                if use_tensor_pos
                else cur_pos
            )
            with capture_triton_launches() as launched:
                nb_c = fn(rk, c, s, sp_arg)
            frames_after_first = frames_after_first or counter.frame_count
            if norm_kind == "rms":
                assert launched == ["sparse_indexer_compress_keys_kernel"]
            nb_ref = update_sparse_indexer_keys_reference_(
                rk, cache_ref, start_pos=sp_arg, cos=c, sin=s, norm=norm
            )
            assert torch.equal(nb_c, nb_ref)
            if norm_kind == "rms":
                _assert_cache_close(cache_c, cache_ref, nb_ref, check_tail=True)
            cur_pos += seq_len
    assert frames_after_first is not None
    assert counter.frame_count == frames_after_first
    if norm_kind == "layer":
        assert counter.frame_count == 1
        _assert_cache_close(cache_c, cache_ref, cur_pos // block_tokens, int8_mode="dequant")


@pytest.mark.gpu
@_REQUIRE_GPU
@pytest.mark.parametrize("cache_dtype", [_BF16, _I8], ids=["bf16", "int8"])
def test_sparse_indexer_strided_slice_dynamic_compile(cache_dtype: torch.dtype) -> None:
    """Verify fullgraph=True, dynamic=True compile over strided slice() views."""
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev).manual_seed(9821 if cache_dtype is _BF16 else 9822)
    specs = sparse_indexer_storage_specs(
        4,
        32,
        128,
        block_tokens=4,
        tail_ring_size=16,
        rope_dim=64,
        dtype=cache_dtype,
        tail_dtype=_BF16,
    )
    arenas = {
        n: torch.zeros((sh[0], 2, *sh[1:]), dtype=dt, device=dev) for n, (sh, dt) in specs.items()
    }
    sibling_before = {n: buf[:, 1].clone() for n, buf in arenas.items()}
    strided_cache = SparseIndexerKeyCache.from_tensors(
        **{n: b[:, 0] for n, b in arenas.items()}, block_tokens=4
    )
    norm = Norm.rms(
        torch.randn((128,), device=dev, dtype=_BF16, generator=gen) * 0.1, weight_offset=1.0
    )
    counter = CompileCounterWithBackend("inductor" if cache_dtype is _I8 else "eager")

    def _step(
        rk: torch.Tensor, c: torch.Tensor, s: torch.Tensor, q: torch.Tensor, pos: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        view = strided_cache.slice(0, 2)
        nb = update_sparse_indexer_keys_(rk, view, start_pos=pos, cos=c, sin=s, norm=norm)
        return sparse_indexer_topk(
            q,
            view.pooled_keys,
            top_k=4,
            block_tokens=4,
            is_causal=True,
            query_offset=pos,
            num_key_blocks=nb,
            key_scales=view.key_scales,
        )

    compiled = torch.compile(_step, fullgraph=True, dynamic=True, backend=counter)
    frames_after_first: int | None = None
    with torch.inference_mode():
        cur_pos = torch.zeros((2,), dtype=torch.int32, device=dev)
        for step_s in (2, 5):
            rk_s = torch.randn((2, step_s, 128), device=dev, dtype=_BF16, generator=gen)
            c_s, s_s = _rand_rope(2, step_s, 64, dtype=_BF16, device=dev, gen=gen)
            assert c_s is not None
            assert s_s is not None
            for t in (rk_s, c_s, s_s):
                torch._dynamo.mark_dynamic(t, 1)
            c_ids, c_cnt = compiled(
                rk_s,
                c_s,
                s_s,
                torch.randn((2, 1, 4, 128), device=dev, dtype=_BF16, generator=gen),
                cur_pos,
            )
            frames_after_first = frames_after_first or counter.frame_count
            assert (c_ids.shape, c_cnt.shape) == ((2, 1, 4), (2, 1))
            cur_pos = cur_pos + step_s
    assert frames_after_first is not None
    assert counter.frame_count == frames_after_first
    for name, buf in arenas.items():
        assert torch.equal(buf[:, 1], sibling_before[name])


@pytest.mark.gpu
@_REQUIRE_GPU
@pytest.mark.parametrize(
    ("cache_dtype", "max_blocks", "seed_blocks", "top_k"),
    [
        pytest.param(_BF16, 64, 10, 8, id="bf16-decode"),
        pytest.param(_I8, 32768, 32760, 512, id="int8-parhist-decode"),
    ],
)
def test_sparse_indexer_decode_cuda_graph_replay(
    cache_dtype: torch.dtype, max_blocks: int, seed_blocks: int, top_k: int
) -> None:
    """Verify repeated CUDA/HIP Graph replay for decode update + topk across block boundaries."""
    dev = torch.device("cuda:0")
    norm = Norm.rms(torch.randn((128,), device=dev, dtype=_BF16))
    g_cache = _alloc_cache(
        1, max_blocks, 128, block_tokens=4, rope_dim=64, dtype=cache_dtype, device=dev
    )
    if cache_dtype is _I8:
        assert g_cache.key_scales is not None
        g_cache.pooled_keys[:, :seed_blocks].random_(-127, 128)
        g_cache.key_scales[:, :seed_blocks].uniform_(0.01, 0.5)
    else:
        with torch.inference_mode():
            update_sparse_indexer_keys_(
                torch.randn((1, seed_blocks * 4, 128), device=dev, dtype=_BF16),
                g_cache,
                start_pos=0,
                cos=torch.randn((1, seed_blocks * 4, 64), device=dev, dtype=_BF16),
                sin=torch.randn((1, seed_blocks * 4, 64), device=dev, dtype=_BF16),
                norm=norm,
            )

    start_tok = seed_blocks * 4
    g_raw = torch.randn((1, 1, 128), device=dev, dtype=_BF16)
    g_cos = torch.randn((1, 1, 64), device=dev, dtype=_BF16)
    g_sin = torch.randn((1, 1, 64), device=dev, dtype=_BF16)
    g_q = torch.randn((1, 1, 4, 128), device=dev, dtype=_BF16)
    g_pos = torch.tensor([start_tok], dtype=torch.int32, device=dev)
    g_ids = torch.empty((1, 1, top_k), dtype=torch.int32, device=dev)
    g_cnt = torch.empty((1, 1), dtype=torch.int32, device=dev)

    def _step(*, advance: bool) -> None:
        nb = update_sparse_indexer_keys_(
            g_raw, g_cache, start_pos=g_pos, cos=g_cos, sin=g_sin, norm=norm
        )
        ids, cnt = sparse_indexer_topk(
            g_q,
            g_cache.pooled_keys,
            top_k,
            block_tokens=4,
            query_offset=g_pos,
            num_key_blocks=nb,
            key_scales=g_cache.key_scales,
        )
        g_ids.copy_(ids)
        g_cnt.copy_(cnt)
        if advance:
            g_pos.add_(1)

    with torch.inference_mode():
        _step(advance=False)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            _step(advance=True)

        g_pos.fill_(start_tok)
        for step in range(5):
            for buf in (g_raw, g_cos, g_sin, g_q):
                buf.normal_()
            graph.replay()
            torch.cuda.synchronize()
            assert int(g_pos.item()) == start_tok + step + 1
            e_ids, e_cnt = sparse_indexer_topk(
                g_q,
                g_cache.pooled_keys,
                top_k,
                block_tokens=4,
                query_offset=g_pos - 1,
                num_key_blocks=g_pos // 4,
                key_scales=g_cache.key_scales,
            )
            assert int(g_cnt.item()) == top_k
            assert torch.equal(g_ids, e_ids)
            assert torch.equal(g_cnt, e_cnt)

    if cache_dtype is _BF16:
        _assert_topk_cudagraph_replay(
            torch.randn((1, 1, 4, 128), device=dev, dtype=_BF16),
            torch.randn((1, 32768, 128), device=dev, dtype=_BF16),
            512,
            steps=3,
            block_tokens=4,
            query_offset=32768 * 4 - 1,
        )


@pytest.mark.gpu
@_REQUIRE_GPU
@pytest.mark.parametrize("cache_dtype", [_BF16, _I8], ids=["bf16", "int8"])
def test_sparse_indexer_packed_aos_cudagraph(cache_dtype: torch.dtype) -> None:
    """Verify explicit CUDA Graph capture & replay over a uint8 PageCache AoS slab."""
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev).manual_seed(9811 if cache_dtype is _BF16 else 9812)
    slab, cache, ref_cache, norm = _make_aos_pair(cache_dtype, dev, gen)

    with torch.inference_mode():
        init_rk = torch.randn((2, 9, 128), device=dev, dtype=_BF16, generator=gen)
        init_c, init_s = _rand_rope(2, 9, 64, dtype=_BF16, device=dev, gen=gen)
        g_view, g_ref = cache.slice(0, 2), ref_cache.slice(0, 2)
        update_sparse_indexer_keys_(init_rk, g_view, start_pos=0, cos=init_c, sin=init_s, norm=norm)
        update_sparse_indexer_keys_reference_(
            init_rk, g_ref, start_pos=0, cos=init_c, sin=init_s, norm=norm
        )

        g_pos = torch.tensor([9, 9], dtype=torch.int32, device=dev)
        g_rk = torch.randn((2, 4, 128), device=dev, dtype=_BF16, generator=gen)
        g_cos, g_sin = _rand_rope(2, 4, 64, dtype=_BF16, device=dev, gen=gen)
        g_q = torch.randn((2, 4, 4, 128), device=dev, dtype=_BF16, generator=gen)

        def _body() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            nb = update_sparse_indexer_keys_(
                g_rk, g_view, start_pos=g_pos, cos=g_cos, sin=g_sin, norm=norm
            )
            ids, cnt = sparse_indexer_topk(
                g_q,
                g_view.pooled_keys,
                top_k=4,
                block_tokens=4,
                is_causal=True,
                query_offset=g_pos,
                num_key_blocks=nb,
                key_scales=g_view.key_scales,
            )
            return nb, ids, cnt

        snap = slab.clone()
        _body()
        slab.copy_(snap)
        torch.cuda.synchronize(dev)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            g_nb, g_ids, g_cnt = _body()
        slab.copy_(snap)
        graph.replay()
        torch.cuda.synchronize(dev)

        ref_nb = update_sparse_indexer_keys_reference_(
            g_rk, g_ref, start_pos=g_pos, cos=g_cos, sin=g_sin, norm=norm
        )
        assert torch.equal(g_nb, ref_nb)
        assert (g_ids.shape, g_cnt.shape) == ((2, 4, 4), (2, 4))


@pytest.mark.gpu
@_REQUIRE_GPU
@pytest.mark.parametrize("block_tokens", [1, 4], ids=["bt1", "bt4"])
@pytest.mark.parametrize("cache_dtype", [_BF16, _I8], ids=["bf16", "int8"])
def test_key_compression_layer_norm_cudagraph(block_tokens: int, cache_dtype: torch.dtype) -> None:
    """Verify CUDA Graph capture and replay with ``Norm.layer``."""
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev).manual_seed(701 + block_tokens)
    layer_norm = Norm.layer(
        torch.randn((128,), device=dev, dtype=_FP32, generator=gen) * 0.2 + 1.0,
        torch.randn((128,), device=dev, dtype=_FP32, generator=gen) * 0.3,
        eps=1e-5,
    )
    g_cache = _alloc_cache(
        2, 32, 128, block_tokens=block_tokens, rope_dim=64, dtype=cache_dtype, device=dev
    )
    g_raw = torch.randn((2, 4, 128), device=dev, dtype=_BF16, generator=gen)
    g_cos, g_sin = _rand_rope(2, 4, 64, dtype=_BF16, device=dev, gen=gen)
    g_pos = torch.tensor([0, 0], dtype=torch.int32, device=dev)

    with torch.inference_mode():
        update_sparse_indexer_keys_(
            g_raw, g_cache, start_pos=g_pos, cos=g_cos, sin=g_sin, norm=layer_norm
        )
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            g_nb = update_sparse_indexer_keys_(
                g_raw, g_cache, start_pos=g_pos, cos=g_cos, sin=g_sin, norm=layer_norm
            )
        g_raw.copy_(torch.randn((2, 4, 128), device=dev, dtype=_BF16, generator=gen) + 3.0)
        g_pos.fill_(4)
        graph.replay()
        torch.cuda.synchronize()

    assert torch.equal(g_nb, torch.full((2,), 8 // block_tokens, dtype=torch.int32, device=dev))
    ref_cache = _alloc_cache(
        2, 32, 128, block_tokens=block_tokens, rope_dim=64, dtype=cache_dtype, device=dev
    )
    update_sparse_indexer_keys_reference_(
        g_raw, ref_cache, start_pos=4, cos=g_cos, sin=g_sin, norm=layer_norm
    )
    _assert_cache_close(
        g_cache, ref_cache, 8 // block_tokens, start=4 // block_tokens, int8_mode="dequant"
    )


@pytest.mark.gpu
@_REQUIRE_GPU
def test_sparse_indexer_non_current_gpu_device() -> None:
    if torch.cuda.device_count() < 2:
        pytest.skip("requires at least 2 GPUs")
    dev0, dev1 = torch.device("cuda:0"), torch.device("cuda:1")
    if torch.cuda.get_device_name(dev1) != torch.cuda.get_device_name(dev0):
        pytest.skip("cuda:1 is a different device architecture")

    torch.cuda.set_device(dev0)
    q = torch.randn((1, 4, 4, 128), device=dev1, dtype=_BF16)
    cache = _alloc_cache(1, 32, 128, block_tokens=4, rope_dim=64, device=dev1)
    raw = torch.randn((1, 48, 128), device=dev1, dtype=_BF16)
    cos = torch.randn((1, 48, 64), device=dev1, dtype=_BF16)
    sin = torch.randn((1, 48, 64), device=dev1, dtype=_BF16)
    with torch.inference_mode():
        nb = update_sparse_indexer_keys_(raw, cache, cos=cos, sin=sin)
        ids, cnt = sparse_indexer_topk(
            q, cache.pooled_keys, 6, block_tokens=4, query_offset=44, num_key_blocks=nb
        )
    assert torch.cuda.current_device() == 0
    assert (ids.device, cnt.device) == (dev1, dev1)
    assert torch.equal(cnt, torch.full((1, 4), 6, dtype=torch.int32, device=dev1))


@pytest.mark.gpu
@_REQUIRE_GPU
@pytest.mark.parametrize("h_idx", [4, 64], ids=["h4", "h64"])
def test_sparse_indexer_topk_large_topk_2048_fused_and_bf16_parity(h_idx: int) -> None:
    """Verify exact parity and kernel launch paths for H=4/64, D=128, top_k=2048 DSA decode."""
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev).manual_seed(9701 + h_idx)
    k_blocks, d_idx, top_k = 32768, 128, 2048

    # 1. Exact integer INT8 parity on fused score_hist -> filter -> finalize.
    q_int = torch.randint(-64, 65, (1, 1, h_idx, d_idx), device=dev, generator=gen)
    q_int[..., 0] = 127
    k_i8 = torch.randint(-64, 65, (1, k_blocks, d_idx), device=dev, generator=gen).to(_I8)
    k_sc = torch.ones((1, k_blocks), device=dev, dtype=_FP32)
    w = torch.rand((1, 1, h_idx), device=dev, dtype=_FP32, generator=gen) + 0.1

    with torch.inference_mode(), capture_triton_launches() as launched:
        got_ids, got_cnt = sparse_indexer_topk(
            q_int.to(_BF16),
            k_i8,
            top_k,
            head_weights=w,
            block_tokens=1,
            scale=1.0,
            is_causal=True,
            query_offset=k_blocks - 1,
            key_scales=k_sc,
        )
    assert "sparse_indexer_score_hist_kernel" in launched, launched
    assert "sparse_indexer_radix_filter_kernel" in launched, launched
    assert "sparse_indexer_radix_finalize_kernel" in launched, launched

    ref_ids, ref_cnt = sparse_indexer_topk_reference(
        q_int.to(_FP32),
        k_i8.to(_FP32),
        top_k,
        head_weights=w,
        block_tokens=1,
        scale=1.0,
        is_causal=True,
        query_offset=k_blocks - 1,
    )
    assert torch.equal(got_cnt, ref_cnt)
    assert torch.equal(got_ids, ref_ids)

    # 2. BF16 non-fused parallel path (score -> radix_hist -> filter -> finalize) at top_k=2048.
    q_bf = torch.randn((1, 1, h_idx, d_idx), device=dev, dtype=_BF16, generator=gen)
    k_bf = torch.randn((1, k_blocks, d_idx), device=dev, dtype=_BF16, generator=gen)
    with torch.inference_mode(), capture_triton_launches() as bf_launched:
        bf_ids, bf_cnt = sparse_indexer_topk(
            q_bf,
            k_bf,
            top_k,
            head_weights=w,
            block_tokens=1,
            is_causal=True,
            query_offset=k_blocks - 1,
        )
    assert "sparse_indexer_score_kernel" in bf_launched, bf_launched
    assert "sparse_indexer_radix_hist_kernel" in bf_launched, bf_launched
    assert "sparse_indexer_radix_filter_kernel" in bf_launched, bf_launched
    assert "sparse_indexer_radix_finalize_kernel" in bf_launched, bf_launched
    bf_ref_ids, bf_ref_cnt = sparse_indexer_topk_reference(
        q_bf,
        k_bf,
        top_k,
        head_weights=w,
        block_tokens=1,
        is_causal=True,
        query_offset=k_blocks - 1,
    )
    _assert_topk_close(
        bf_ids,
        bf_cnt,
        bf_ref_ids,
        bf_ref_cnt,
        query=q_bf,
        key=k_bf,
        head_weights=w,
        tol=2e-2,
    )


@pytest.mark.gpu
@_REQUIRE_GPU
@pytest.mark.parametrize(
    ("top_k", "n_tied"),
    [
        pytest.param(2048, 2500, id="tk2048-inreg-regcap4096-ncands3500"),
        pytest.param(2048, 4000, id="tk2048-multitile-blockn2048-ncands5000"),
        pytest.param(2048, 33000, id="tk2048-overflow-candcap-fallback"),
        pytest.param(1536, 2000, id="tk1536-nonpow2-inreg-masked-sort"),
    ],
)
def test_sparse_indexer_topk_2048_controlled_tie_branches(top_k: int, n_tied: int) -> None:
    """Force in-register, multi-tile, cand_cap overflow, and masked-sort tie-breaks (>512)."""
    dev = torch.device("cuda:0")
    overflow = n_tied > 4000
    k_blocks, h_idx, d_idx = (65536 if overflow else 32768), 4, 128
    n_spikes = 1000
    q = torch.ones((1, 1, h_idx, d_idx), device=dev, dtype=_BF16)
    # Background keys score 0.0 (ReLU of negative dot product); spikes score highest;
    # n_tied keys tie strictly at the rank-top_k boundary (done == 0 -> tie-break by lowest ID).
    k_i8 = torch.full((1, k_blocks, d_idx), -1, device=dev, dtype=_I8)
    spike_base = 40000 if overflow else 20000
    tied_step = 1 if overflow else 2
    spike_ids = torch.arange(spike_base, spike_base + n_spikes * 3, 3, device=dev, dtype=torch.long)
    tied_ids = torch.arange(100, 100 + n_tied * tied_step, tied_step, device=dev, dtype=torch.long)
    k_i8[0, tied_ids, :] = 1
    k_i8[0, spike_ids, :] = 4
    k_sc = torch.ones((1, k_blocks), device=dev, dtype=_FP32)

    with torch.inference_mode(), capture_triton_launches() as launched:
        got_ids, got_cnt = sparse_indexer_topk(
            q,
            k_i8,
            top_k,
            block_tokens=1,
            scale=1.0,
            is_causal=False,
            key_scales=k_sc,
        )
    assert "sparse_indexer_radix_finalize_kernel" in launched, launched
    expected_ids = (
        torch.cat((spike_ids, tied_ids[: top_k - n_spikes])).sort().values.to(torch.int32)
    )
    assert torch.equal(got_cnt, torch.tensor([[top_k]], dtype=torch.int32, device=dev))
    assert torch.equal(got_ids[0, 0], expected_ids)


@pytest.mark.gpu
@_REQUIRE_GPU
@pytest.mark.parametrize(
    "n_zeros",
    [
        pytest.param(2200, id="inreg-zero-tie"),
        pytest.param(6000, id="over-regcap-under-candcap-zero-tie"),
    ],
)
def test_sparse_indexer_topk_finalize_zero_bin_tie_fast_exit_parity(n_zeros: int) -> None:
    """Verify exact ascending tie-break parity on zero_bin ties inside and above reg_cap."""
    dev = torch.device("cuda:0")
    k_blocks, h_idx, d_idx, top_k = 32768, 4, 128, 2048
    n_pos_spikes = 600
    # Signed negative head weights make positive dots negative, leaving exact 0.0 ReLU scores as
    # the winning tie bin unless overridden by a positive-weighted head.
    q = torch.empty((1, 1, h_idx, d_idx), device=dev, dtype=_BF16)
    w = torch.tensor([[[1.0, -1.0, -1.0, -1.0]]], device=dev, dtype=_FP32)
    k_i8 = torch.empty((1, k_blocks, d_idx), device=dev, dtype=_I8)
    zero_ids = torch.arange(50, 50 + n_zeros * 3, 3, device=dev, dtype=torch.long)
    # Place strictly positive spikes AFTER all zero ties to prove ordered emit never truncates them.
    spike_ids = torch.arange(25000, 25000 + n_pos_spikes * 5, 5, device=dev, dtype=torch.long)
    q[0, 0, 0, :64] = 2.0
    q[0, 0, 0, 64:] = -2.0
    q[0, 0, 1:, :64] = -2.0
    q[0, 0, 1:, 64:] = 2.0
    k_i8[0, :, :64] = -1  # head 0 dot < 0, heads 1..3 dot > 0 -> negative score
    k_i8[0, :, 64:] = 1
    k_i8[0, zero_ids, :64] = -1
    k_i8[0, zero_ids, 64:] = -1  # dot == 0 on all heads -> exact +0.0 score
    k_i8[0, spike_ids, :64] = 2
    k_i8[0, spike_ids, 64:] = -2  # head 0 dot > 0, heads 1..3 dot < 0 -> strictly positive score
    k_sc = torch.ones((1, k_blocks), device=dev, dtype=_FP32)

    with torch.inference_mode(), capture_triton_launches() as launched:
        got_ids, got_cnt = sparse_indexer_topk(
            q,
            k_i8,
            top_k,
            head_weights=w,
            block_tokens=1,
            scale=1.0,
            is_causal=False,
            key_scales=k_sc,
        )
    assert "sparse_indexer_radix_finalize_kernel" in launched, launched
    expected_ids = (
        torch.cat((spike_ids, zero_ids[: top_k - n_pos_spikes])).sort().values.to(torch.int32)
    )
    assert torch.equal(got_cnt, torch.tensor([[top_k]], dtype=torch.int32, device=dev))
    assert torch.equal(got_ids[0, 0], expected_ids)


@pytest.mark.gpu
@_REQUIRE_GPU
def test_sparse_indexer_topk_single_tile_8192_and_prefill_64_parity() -> None:
    """Verify LDS-atomic single-tile K=8192 (with open tail/causal) and Q=64 parallel prefill."""
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev).manual_seed(9802)

    # 1. Single-tile 8-bit at K=8192 with causal bounds, window_left, open tail, and boundary ties.
    # Use exact integer Q with amax=127 so dynamic Q INT8 quantization is lossless -> bit-exact IDs.
    q8 = torch.randint(-32, 33, (2, 4, 4, 128), device=dev, generator=gen)
    q8[..., 0] = 127
    k8 = torch.randint(-32, 33, (2, 8192, 128), device=dev, dtype=_I8, generator=gen)
    # Force many identical scores inside batch 1's active window [3190, 8190) so the 16-warp
    # single-tile done == 0 (eq_rank <= rem) tie-break path is directly verified bit-exact.
    k8[1, 3200:7200] = k8[1, 3200]
    ks8 = torch.ones((2, 8192), device=dev, dtype=_FP32)
    w8 = torch.randn((2, 4, 4), device=dev, dtype=_FP32, generator=gen)
    q_off8 = torch.tensor([100, 8190 * 4 + 2], device=dev, dtype=torch.int32)
    with torch.inference_mode(), capture_triton_launches() as launched8:
        ids8, cnt8, ts8, tl8 = sparse_indexer_topk(
            q8.to(_BF16),
            k8,
            2048,
            head_weights=w8,
            block_tokens=4,
            scale=1.0,
            is_causal=True,
            window_left=20000,
            query_offset=q_off8,
            return_open_tail=True,
            key_scales=ks8,
        )
    assert "sparse_indexer_radix_single_tile_kernel" in launched8, launched8
    ref_ids8, ref_cnt8, ref_ts8, ref_tl8 = sparse_indexer_topk_reference(
        q8.to(_FP32),
        k8.to(_FP32),
        2048,
        head_weights=w8,
        block_tokens=4,
        scale=1.0,
        is_causal=True,
        window_left=20000,
        query_offset=q_off8,
        return_open_tail=True,
    )
    assert torch.equal(cnt8, ref_cnt8)
    assert torch.equal(ts8, ref_ts8)
    assert torch.equal(tl8, ref_tl8)
    assert torch.equal(ids8, ref_ids8)

    # 2. Prefill Q=32 (q_subs=2) with non-div16 K=32771 and Q=64 (q_subs=4) with K=32768.
    for seq_q, k_len in ((32, 32771), (64, 32768)):
        qp = torch.randint(-32, 33, (1, seq_q, 4, 128), device=dev, generator=gen)
        qp[..., 0] = 127
        kp = torch.randint(-32, 33, (1, k_len, 128), device=dev, generator=gen).to(_I8)
        ksp = torch.ones((1, k_len), device=dev, dtype=_FP32)
        wp = torch.randn((1, seq_q, 4), device=dev, dtype=_FP32, generator=gen)
        with torch.inference_mode(), capture_triton_launches() as launched_p:
            ids_p, cnt_p = sparse_indexer_topk(
                qp.to(_BF16),
                kp,
                2048,
                head_weights=wp,
                block_tokens=1,
                scale=1.0,
                is_causal=True,
                query_offset=k_len - seq_q,
                key_scales=ksp,
            )
        assert "sparse_indexer_score_kernel" in launched_p, launched_p
        assert "sparse_indexer_radix_hist_kernel" in launched_p, launched_p
        ref_ids_p, ref_cnt_p = sparse_indexer_topk_reference(
            qp.to(_FP32),
            kp.to(_FP32),
            2048,
            head_weights=wp,
            block_tokens=1,
            scale=1.0,
            is_causal=True,
            query_offset=k_len - seq_q,
        )
        assert torch.equal(cnt_p, ref_cnt_p)
        assert torch.equal(ids_p, ref_ids_p)


@pytest.mark.gpu
@_REQUIRE_GPU
def test_sparse_indexer_topk_single_tile_16384_two_chunk_parity() -> None:
    """Verify 2-half block_n=16384 single-tile LDS radix across ties, tails, and non-div16 K."""
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev).manual_seed(9816)

    # 1. K=16384 with short row (batch 0: visible <= top_k) and heavy ties spanning the 8192 half
    # boundary (batch 1: tests n_eq0/eq_rank1 and n_take0/slot1).
    q16 = torch.randint(-32, 33, (2, 4, 4, 128), device=dev, generator=gen)
    q16[..., 0] = 127
    k16 = torch.randint(-32, 33, (2, 16384, 128), device=dev, dtype=_I8, generator=gen)
    k16[1, 6000:12000] = k16[1, 6000]
    ks16 = torch.ones((2, 16384), device=dev, dtype=_FP32)
    w16 = torch.randn((2, 4, 4), device=dev, dtype=_FP32, generator=gen)
    q_off16 = torch.tensor([2500 * 4 + 1, 16380 * 4 + 3], device=dev, dtype=torch.int32)
    with torch.inference_mode(), capture_triton_launches() as launched16:
        ids16, cnt16, ts16, tl16 = sparse_indexer_topk(
            q16.to(_BF16),
            k16,
            3072,
            head_weights=w16,
            block_tokens=4,
            scale=1.0,
            is_causal=True,
            window_left=50000,
            query_offset=q_off16,
            return_open_tail=True,
            key_scales=ks16,
        )
    assert "sparse_indexer_radix_single_tile_kernel" in launched16, launched16
    ref_ids16, ref_cnt16, ref_ts16, ref_tl16 = sparse_indexer_topk_reference(
        q16.to(_FP32),
        k16.to(_FP32),
        3072,
        head_weights=w16,
        block_tokens=4,
        scale=1.0,
        is_causal=True,
        window_left=50000,
        query_offset=q_off16,
        return_open_tail=True,
    )
    assert torch.equal(cnt16, ref_cnt16)
    assert torch.equal(ts16, ref_ts16)
    assert torch.equal(tl16, ref_tl16)
    assert torch.equal(ids16, ref_ids16)

    # 2. Non-div16 K=12291 decode (PDL on sm120+, second half masked by idx1 < k_blocks).
    q_nd = torch.randint(-32, 33, (1, 1, 4, 128), device=dev, generator=gen)
    q_nd[..., 0] = 127
    k_nd = torch.randint(-32, 33, (1, 12291, 128), device=dev, dtype=_I8, generator=gen)
    ks_nd = torch.ones((1, 12291), device=dev, dtype=_FP32)
    with torch.inference_mode(), capture_triton_launches() as launched_nd:
        ids_nd, cnt_nd = sparse_indexer_topk(
            q_nd.to(_BF16), k_nd, 2048, is_causal=False, scale=1.0, key_scales=ks_nd
        )
    assert "sparse_indexer_radix_single_tile_kernel" in launched_nd, launched_nd
    ref_ids_nd, ref_cnt_nd = sparse_indexer_topk_reference(
        q_nd.to(_FP32), k_nd.to(_FP32), 2048, is_causal=False, scale=1.0
    )
    assert torch.equal(cnt_nd, ref_cnt_nd)
    assert torch.equal(ids_nd, ref_ids_nd)

    # 3. Second-half short-row emit (top_k=9000 > 8192 with visible=8500: covers idx1_short valid
    # IDs [8192..8499] and -1 padding [8500..8999] in the second 8192-element half).
    q_sr = torch.randint(-32, 33, (1, 1, 4, 128), device=dev, generator=gen)
    k_sr = torch.randint(-32, 33, (1, 16384, 128), device=dev, dtype=_I8, generator=gen)
    ks_sr = torch.ones((1, 16384), device=dev, dtype=_FP32)
    with torch.inference_mode(), capture_triton_launches() as launched_sr:
        ids_sr, cnt_sr = sparse_indexer_topk(
            q_sr.to(_BF16),
            k_sr,
            9000,
            is_causal=True,
            query_offset=8500,
            scale=1.0,
            key_scales=ks_sr,
        )
    assert "sparse_indexer_radix_single_tile_kernel" in launched_sr, launched_sr
    ref_ids_sr, ref_cnt_sr = sparse_indexer_topk_reference(
        q_sr.to(_FP32), k_sr.to(_FP32), 9000, is_causal=True, query_offset=8500, scale=1.0
    )
    assert torch.equal(cnt_sr, ref_cnt_sr)
    assert torch.equal(ids_sr, ref_ids_sr)


@pytest.mark.gpu
@_REQUIRE_GPU
def test_sparse_indexer_topk_over_2048_no_cand_workspace_parity() -> None:
    """Verify top_k > 2048 (no-cand-workspace finalize) parity, ties, and CUDA/HIP Graph replay."""
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev).manual_seed(9832)

    # 1. Q=1 INT8 decode with top_k=3072 at K=20000 (sm120+ PDL: finalize waits before hist load).
    q1 = torch.randint(-32, 33, (1, 1, 4, 128), device=dev, generator=gen)
    q1[..., 0] = 127
    k1 = torch.randint(-32, 33, (1, 20000, 128), device=dev, dtype=_I8, generator=gen)
    k1[0, 5000:11000] = k1[0, 5000]
    ks1 = torch.ones((1, 20000), device=dev, dtype=_FP32)
    with torch.inference_mode(), capture_triton_launches() as launched1:
        ids1, cnt1 = sparse_indexer_topk(
            q1.to(_BF16), k1, 3072, is_causal=False, scale=1.0, key_scales=ks1
        )
    assert "sparse_indexer_radix_finalize_kernel" in launched1, launched1
    assert "sparse_indexer_radix_filter_kernel" not in launched1, launched1
    ref_ids1, ref_cnt1 = sparse_indexer_topk_reference(
        q1.to(_FP32), k1.to(_FP32), 3072, is_causal=False, scale=1.0
    )
    assert torch.equal(cnt1, ref_cnt1)
    assert torch.equal(ids1, ref_ids1)

    # Verify mutated-input CUDA/HIP Graph replay on the PDL no-cand-workspace finalize path.
    _assert_topk_cudagraph_replay(
        q1.to(_BF16), k1, 3072, gen=gen, is_causal=False, scale=1.0, key_scales=ks1
    )

    # 2. Q=4 BF16 with top_k=4096 at K=32768 covering distinct scores, exact cut, and zero ties.
    k_bf = torch.zeros((1, 32768, 128), device=dev, dtype=_FP32)
    k_bf[0, :, 0] = torch.rand((32768,), device=dev, generator=gen) * 10.0 + 0.1
    k_bf[0, torch.arange(3, 3 + 4096 * 7, 7, device=dev), 1] = 100.0  # exact n_cands == top_k
    k_bf[0, [50, 999, 15000, 31000], 2] = 50.0  # all-zero winning tie bin
    k_bf[0, 100:8000, 3] = 5.0  # non-zero tie bin
    k_bf[0, [10, 12000, 29000], 3] = 20.0
    q_bf = torch.zeros((1, 4, 4, 128), device=dev, dtype=_FP32)
    for r in range(4):
        q_bf[0, r, 0, r] = 1.0
    with torch.inference_mode(), capture_triton_launches() as launched2:
        ids2, cnt2 = sparse_indexer_topk(q_bf, k_bf, 4096, is_causal=False, scale=1.0)
    assert "sparse_indexer_radix_hist_kernel" in launched2, launched2
    assert "sparse_indexer_radix_finalize_kernel" in launched2, launched2
    assert "sparse_indexer_radix_filter_kernel" not in launched2, launched2
    ref_ids2, ref_cnt2 = sparse_indexer_topk_reference(q_bf, k_bf, 4096, is_causal=False, scale=1.0)
    assert torch.equal(cnt2, ref_cnt2)
    assert torch.equal(ids2, ref_ids2)


@triton.jit
def _pdl_delayed_fill_bf16_kernel(out_ptr, numel, val, delay_ns, block: tl.constexpr):
    """Preceding SM120+ PDL primary that signals dependents before finishing its global store."""
    tl.extra.cuda.gdc_launch_dependents()
    tl.inline_asm_elementwise(
        asm="nanosleep.u32 $1;",
        constraints="=r,r",
        args=[delay_ns],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )
    offs = tl.program_id(0) * block + tl.arange(0, block)
    tl.store(out_ptr + offs, tl.full((block,), val, dtype=tl.bfloat16), mask=offs < numel)


@pytest.mark.gpu
@pytest.mark.skipif(not sm12x_available(), reason="requires NVIDIA SM120+ PDL hardware")
@pytest.mark.parametrize(
    ("is_int8", "seq_q", "k_blocks", "expected_entry_kernel"),
    [
        pytest.param(True, 1, 4096, "sparse_indexer_score_hist_kernel", id="int8-q1-score-hist"),
        pytest.param(True, 1, 32768, "sparse_indexer_zero_hist_kernel", id="int8-q1-zero-hist"),
        pytest.param(True, 4, 4096, "sparse_indexer_quantize_q_int8_kernel", id="int8-q4-quant-q"),
        pytest.param(False, 4, 4096, "sparse_indexer_score_kernel", id="bf16-q4-score"),
    ],
)
def test_gpu_sparse_indexer_pdl_waits_for_preceding_pdl_producer(
    is_int8: bool, seq_q: int, k_blocks: int, expected_entry_kernel: str
) -> None:
    """Primary-only sparse_indexer entry kernels must not launch early behind a PDL producer."""
    dev = torch.device("cuda:0")
    q = torch.zeros((1, seq_q, 4, 128), device=dev, dtype=_BF16)
    k_base = torch.arange(k_blocks, device=dev, dtype=torch.int32).view(1, k_blocks, 1)
    if is_int8:
        k = ((k_base.expand(1, k_blocks, 128) % 120) - 60).to(_I8).contiguous()
        ks: torch.Tensor | None = torch.linspace(0.01, 1.0, k_blocks, device=dev).view(1, k_blocks)
    else:
        k = (
            torch.linspace(-1.0, 1.0, k_blocks, device=dev, dtype=_BF16)
            .view(1, k_blocks, 1)
            .expand(1, k_blocks, 128)
            .contiguous()
        )
        ks = None
    qoff = k_blocks - seq_q
    with torch.inference_mode():
        ref_ids, _ = sparse_indexer_topk(
            torch.ones_like(q), k, 64, query_offset=qoff, key_scales=ks
        )
        zero_ids, _ = sparse_indexer_topk(
            torch.zeros_like(q), k, 64, query_offset=qoff, key_scales=ks
        )
        assert not torch.equal(ref_ids, zero_ids)

        block = 256
        grid = ((q.numel() + block - 1) // block,)
        _pdl_delayed_fill_bf16_kernel[grid](q, q.numel(), 1.0, 1, block=block)
        with capture_triton_launches() as launched:
            _ = sparse_indexer_topk(q, k, 64, query_offset=qoff, key_scales=ks)
        assert launched[:1] == [expected_entry_kernel], launched
        torch.cuda.synchronize()

        for step in range(6):
            q.zero_()
            _pdl_delayed_fill_bf16_kernel[grid](q, q.numel(), 1.0, 500_000, block=block)
            out_ids, _ = sparse_indexer_topk(q, k, 64, query_offset=qoff, key_scales=ks)
            torch.cuda.synchronize()
            assert torch.equal(out_ids, ref_ids), f"eager PDL race at step {step}"

        graph_out = torch.empty_like(ref_ids)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            q.zero_()
            _pdl_delayed_fill_bf16_kernel[grid](q, q.numel(), 1.0, 500_000, block=block)
            out_, _ = sparse_indexer_topk(q, k, 64, query_offset=qoff, key_scales=ks)
            graph_out.copy_(out_)
        for step in range(6):
            graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(graph_out, ref_ids), f"CUDA Graph PDL race at step {step}"


@pytest.mark.gpu
@_REQUIRE_GPU
@pytest.mark.parametrize(
    ("h_idx", "seq_q"),
    [
        pytest.param(4, 5, id="h4-q5"),
        pytest.param(4, 6, id="h4-q6"),
        pytest.param(16, 5, id="h16-q5"),
        pytest.param(16, 7, id="h16-q7"),
        pytest.param(32, 5, id="h32-q5"),
    ],
)
def test_gpu_sparse_indexer_non_multiple_seq_q_single_chunk_and_parity(
    h_idx: int, seq_q: int
) -> None:
    """Non-multiple seq_q fitting in workspace runs in 1 chunk (with q_subs=2 for h16/h32)."""
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev).manual_seed(9840 + h_idx * 13 + seq_q)
    batch, k_blocks, d_idx, top_k = 8, 4096, 128, 128
    # Exact integer queries + dyadic scales guarantee lossless INT8 quantization and exact parity.
    q_int = torch.randint(-12, 13, (batch, seq_q, h_idx, d_idx), device=dev, generator=gen)
    q_int[..., 0] = 127
    q = q_int.to(_BF16)
    k = torch.randint(-64, 65, (batch, k_blocks, d_idx), device=dev, generator=gen).to(_I8)
    ks = torch.randint(1, 9, (batch, k_blocks), device=dev, generator=gen).to(_FP32) * 0.125
    hw = torch.randint(-3, 4, (batch, seq_q, h_idx), device=dev, generator=gen).to(_FP32)
    qoff = k_blocks - seq_q

    target = AcceleratorTarget.from_device(dev)
    if h_idx in (16, 32):
        plan = select_score_plan(
            target,
            SparseIndexerScoreInputs(
                q_chunk=seq_q,
                k_blocks=k_blocks,
                h_idx=h_idx,
                d_idx=d_idx,
                is_int8=True,
                batch=batch,
            ),
            num_sms=device_multiprocessor_count(dev),
        )
        assert plan.q_subs == 2

    with torch.inference_mode(), capture_triton_launches() as launched:
        ids, cnt = sparse_indexer_topk(
            q, k, top_k, head_weights=hw, scale=1.0, query_offset=qoff, key_scales=ks
        )
    assert launched.count("sparse_indexer_score_kernel") == 1, launched
    assert launched.count("sparse_indexer_radix_single_tile_kernel") == 1, launched
    ref_ids, ref_cnt = sparse_indexer_topk_reference(
        q, k, top_k, head_weights=hw, scale=1.0, query_offset=qoff, key_scales=ks
    )
    assert torch.equal(cnt, ref_cnt)
    assert torch.equal(ids, ref_ids)
